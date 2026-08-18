"""
renderer.py
-----------
Phase 5: encodes the reframed frames and carries the original audio across.

Frames are piped straight into FFmpeg's stdin as raw BGR24 and encoded in a
single pass, with the source file supplied as a second input purely so its audio
stream can be mapped into the output. Nothing intermediate is written to disk.

## Why FFmpeg and not cv2.VideoWriter

`cv2.VideoWriter` has no concept of an audio stream. It cannot carry one, and it
cannot be made to -- so a VideoWriter pipeline silently produces a mute file no
matter what else is done. It is also limited to whatever codecs the local OpenCV
build happens to bundle; `mp4v` is fine for inspection but is not what players
and social platforms expect. FFmpeg gives H.264 in yuv420p, a real audio mux,
and `+faststart`, which is what makes a file play everywhere.

## Frame rate is a rational, not a float

The source frame rate is read from FFprobe as an exact rational
(`24000/1001`) and handed to FFmpeg unchanged. Passing OpenCV's float instead --
23.976023976023978, or worse a rounded 23.98 -- puts a small error in the frame
duration which accumulates over the length of the clip and shows up as audio
drifting out of sync near the end. Using the rational makes the video timebase
identical to the source's, so drift is impossible by construction.

## On lengths not matching exactly

A source's audio stream is often slightly *longer* than its video stream
(measured on the dataset: 26.122s of audio against 26.067s of video, and the
container reports the longer of the two). That is a property of the source, not
an error, so the full audio is kept and the output ends up matching the source
container's duration.

`-shortest` is therefore NOT used for a full render -- it would truncate real
audio to the video's length. It *is* used when only part of the video is
rendered (`--max-seconds`), where the audio genuinely must be cut to match.
"""

from __future__ import annotations
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

import config


class FFmpegNotFound(RuntimeError):
    pass


class RenderError(RuntimeError):
    pass


@dataclass
class SourceInfo:
    """What the renderer needs to know about the input file."""

    path: str
    frame_rate: str            # rate used for rendering, exact rational
    nominal_frame_rate: str    # the container's r_frame_rate, for reporting
    fps_float: float
    has_audio: bool
    audio_codec: Optional[str]
    duration: Optional[float]

    @property
    def can_copy_audio(self) -> bool:
        """
        True when the audio stream can be remuxed untouched.

        AAC and MP3 are both valid in an MP4 container, so they go through
        bit-exact. Anything else (Opus, Vorbis, PCM) is re-encoded to AAC --
        transparent enough at the configured bitrate, and it keeps the output
        playable rather than producing a technically-valid file that some
        players refuse.
        """
        return self.audio_codec in {"aac", "mp3"}


def _ffprobe(args: list) -> str:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", *args],
        capture_output=True, text=True,
    )
    return proc.stdout.strip()


def ensure_ffmpeg() -> None:
    """Fail early and clearly if FFmpeg is missing, rather than at first write."""
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise FFmpegNotFound(
                f"{tool} was not found on PATH. FFmpeg is required for rendering "
                f"(OpenCV cannot write audio). Install it and ensure "
                f"'{tool} -version' works."
            )


def probe_source(path: str) -> SourceInfo:
    """Read the exact frame rate and audio details straight from the container."""
    ensure_ffmpeg()
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    nominal = _ffprobe(["-select_streams", "v:0", "-show_entries",
                        "stream=r_frame_rate", "-of", "csv=p=0", path])
    if not nominal or nominal == "0/0":
        nominal = "30/1"

    average = _ffprobe(["-select_streams", "v:0", "-show_entries",
                        "stream=avg_frame_rate", "-of", "csv=p=0", path])

    rate = _choose_frame_rate(nominal, average)

    try:
        num, den = rate.split("/")
        fps_float = float(num) / float(den)
    except (ValueError, ZeroDivisionError):
        rate, fps_float = "30/1", 30.0

    audio_codec = _ffprobe(["-select_streams", "a:0", "-show_entries",
                            "stream=codec_name", "-of", "csv=p=0", path]) or None

    duration_raw = _ffprobe(["-show_entries", "format=duration", "-of", "csv=p=0", path])
    try:
        duration = float(duration_raw)
    except ValueError:
        duration = None

    return SourceInfo(
        path=path,
        frame_rate=rate,
        nominal_frame_rate=nominal,
        fps_float=fps_float,
        has_audio=audio_codec is not None,
        audio_codec=audio_codec,
        duration=duration,
    )


def _rational(value: str):
    """Parse "num/den" into a float, or None if it is not usable."""
    if not value or "/" not in value:
        return None
    num, den = value.split("/", 1)
    try:
        num_f, den_f = float(num), float(den)
    except ValueError:
        return None
    if den_f == 0 or num_f <= 0:
        return None
    return num_f / den_f


def _choose_frame_rate(nominal: str, average: str, tolerance: float = 0.002) -> str:
    """
    Pick the frame rate to render at: avg_frame_rate when it differs
    meaningfully from r_frame_rate, otherwise r_frame_rate.

    r_frame_rate is the container's *nominal* rate (60000/1001). avg_frame_rate
    is frames divided by duration, so rendering at it reproduces the source's
    own video timeline exactly, by construction.

    Usually they agree and this returns the nominal rate. They diverge when the
    container stores presentation timestamps at a precision that cannot express
    the frame interval. Measured on the dataset's 59.94fps clip: its timebase is
    milliseconds, 16.683ms is not representable, so frames alternate between 16
    and 17ms and the real timeline runs 70.801s rather than the 70.287s that
    4213 frames at 60000/1001 implies.

    Rendering that at the nominal rate produces a video half a second shorter
    than the source's own timeline, while the audio is copied at full length --
    so the two progressively separate and end up ~0.5s apart, which is well past
    the ~100ms where lip sync becomes visibly wrong. Rendering at the average
    rate keeps total duration identical to the source and the two stay locked.

    The tolerance (0.2%) keeps ordinary rounding noise -- avg and nominal
    differing in the fifth decimal -- from switching rates for no reason.
    """
    nominal_f = _rational(nominal)
    average_f = _rational(average)
    if nominal_f is None:
        return average if average_f is not None else "30/1"
    if average_f is None:
        return nominal
    if abs(average_f - nominal_f) / nominal_f > tolerance:
        return average
    return nominal


def resize_for_output(frame: np.ndarray, out_width: int, out_height: int) -> np.ndarray:
    """
    Resize a cropped frame to the output size, choosing the interpolation that
    suits the direction.

    INTER_AREA is the correct choice when shrinking -- it averages over the
    source pixels instead of point-sampling them, which is what avoids aliasing.
    It is a poor choice when enlarging, so upscaling uses Lanczos, which keeps
    noticeably more detail than bilinear. Upscaling is the common case here: a
    9:16 window cut from a 16:9 frame is narrow, so it is usually being enlarged
    to reach the output width.
    """
    h, w = frame.shape[:2]
    if (out_width, out_height) == (w, h):
        return frame
    shrinking = out_width * out_height < w * h
    interp = cv2.INTER_AREA if shrinking else cv2.INTER_LANCZOS4
    return cv2.resize(frame, (out_width, out_height), interpolation=interp)


class PortraitRenderer:
    """
    Streams frames into FFmpeg and produces the finished portrait file.

    Use as a context manager so the pipe is always closed and FFmpeg always
    reaped, even if the caller raises partway through a video:

        with PortraitRenderer(info, "out.mp4", 1080, 1920) as r:
            for frame in frames:
                r.write(frame)
    """

    def __init__(
        self,
        source: SourceInfo,
        output_path: str,
        out_width: int,
        out_height: int,
        include_audio: bool = True,
        trim_audio_to_video: bool = False,
        crf: Optional[int] = None,
        preset: Optional[str] = None,
    ):
        ensure_ffmpeg()

        if out_width % 2 or out_height % 2:
            # libx264 with yuv420p subsamples chroma 2x2, so odd dimensions are
            # rejected outright. Caught here rather than surfacing as an opaque
            # encoder error 200 frames in.
            raise ValueError(
                f"output dimensions must both be even for yuv420p H.264 "
                f"(got {out_width}x{out_height})"
            )

        self.source = source
        self.output_path = output_path
        self.out_width = out_width
        self.out_height = out_height
        self.include_audio = include_audio and source.has_audio
        self.trim_audio_to_video = trim_audio_to_video
        self.crf = config.H264_CRF if crf is None else crf
        self.preset = config.H264_PRESET if preset is None else preset

        self.frames_written = 0
        self._proc: Optional[subprocess.Popen] = None
        self._stderr_file = None

    # -- command construction ----------------------------------------------

    def build_command(self) -> list:
        """The full FFmpeg invocation. Split out so it can be unit-tested."""
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            # Input 0: our frames, arriving raw on stdin.
            "-f", "rawvideo",
            "-pixel_format", "bgr24",          # OpenCV's native channel order
            "-video_size", f"{self.out_width}x{self.out_height}",
            "-framerate", self.source.frame_rate,   # exact rational, not a float
            "-i", "pipe:0",
        ]

        if self.include_audio:
            cmd += ["-i", self.source.path]

        cmd += ["-map", "0:v:0"]
        if self.include_audio:
            cmd += ["-map", "1:a:0"]

        cmd += [
            "-c:v", "libx264",
            "-preset", self.preset,
            "-crf", str(self.crf),
            "-pix_fmt", "yuv420p",             # the profile players actually accept
            "-r", self.source.frame_rate,      # output timebase matches the source
        ]

        if self.include_audio:
            if self.source.can_copy_audio:
                cmd += ["-c:a", "copy"]        # bit-exact, no generation loss
            else:
                cmd += ["-c:a", "aac", "-b:a", config.AUDIO_BITRATE]

        if self.trim_audio_to_video:
            # Only when rendering part of a video: the audio is full length and
            # genuinely has to be cut. Never on a full render -- see the module
            # docstring on source audio legitimately outrunning source video.
            cmd += ["-shortest"]

        cmd += ["-movflags", "+faststart", self.output_path]
        return cmd

    def describe(self) -> str:
        if not self.source.has_audio:
            audio = "no audio in source"
        elif not self.include_audio:
            audio = "audio dropped (--no-audio)"
        elif self.source.can_copy_audio:
            audio = f"audio {self.source.audio_codec} copied bit-exact"
        else:
            audio = f"audio {self.source.audio_codec} -> aac {config.AUDIO_BITRATE}"
        rate = self.source.frame_rate
        if rate != self.source.nominal_frame_rate:
            rate += f" (avg; container reports {self.source.nominal_frame_rate})"
        return (
            f"{self.out_width}x{self.out_height} @ {rate} "
            f"| H.264 crf={self.crf} preset={self.preset} | {audio}"
        )

    # -- lifecycle ----------------------------------------------------------

    def start(self) -> None:
        out_dir = os.path.dirname(os.path.abspath(self.output_path))
        os.makedirs(out_dir, exist_ok=True)

        # FFmpeg's stderr goes to a temp file rather than a pipe: on a long
        # render a PIPE can fill and deadlock the process while we are still
        # writing frames into stdin.
        self._stderr_file = tempfile.TemporaryFile(mode="w+")
        self._proc = subprocess.Popen(
            self.build_command(),
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=self._stderr_file,
        )

    def write(self, cropped_frame: np.ndarray) -> None:
        """Resize a cropped frame to the output size and hand it to FFmpeg."""
        if self._proc is None:
            raise RenderError("renderer was not started")

        frame = resize_for_output(cropped_frame, self.out_width, self.out_height)
        if not frame.flags["C_CONTIGUOUS"]:
            frame = np.ascontiguousarray(frame)

        try:
            self._proc.stdin.write(frame.tobytes())
        except (BrokenPipeError, OSError):
            # FFmpeg exited early; its stderr explains why far better than the
            # pipe error does.
            raise RenderError(
                f"FFmpeg stopped accepting frames after {self.frames_written} "
                f"frames.\n{self._read_stderr()}"
            ) from None
        self.frames_written += 1

    def close(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.stdin and not self._proc.stdin.closed:
                self._proc.stdin.close()
            returncode = self._proc.wait()
            if returncode != 0:
                raise RenderError(
                    f"FFmpeg exited with code {returncode}.\n{self._read_stderr()}"
                )
        finally:
            self._proc = None
            if self._stderr_file is not None:
                self._stderr_file.close()
                self._stderr_file = None

    def _read_stderr(self, tail_lines: int = 20) -> str:
        if self._stderr_file is None:
            return "(no FFmpeg output captured)"
        try:
            self._stderr_file.seek(0)
            text = self._stderr_file.read().strip()
        except ValueError:
            return "(FFmpeg output unavailable)"
        if not text:
            return "(FFmpeg produced no error output)"
        lines = text.splitlines()
        return "\n".join(lines[-tail_lines:])

    def __enter__(self) -> "PortraitRenderer":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is not None:
            # The caller already failed; tear FFmpeg down without masking the
            # original exception with a render error about the truncated stream.
            if self._proc is not None:
                try:
                    if self._proc.stdin and not self._proc.stdin.closed:
                        self._proc.stdin.close()
                    self._proc.wait(timeout=10)
                except Exception:
                    self._proc.kill()
                finally:
                    self._proc = None
                    if self._stderr_file is not None:
                        self._stderr_file.close()
                        self._stderr_file = None
            return False
        self.close()
        return False


def output_size_for(window_width: float, window_height: float, target_height: int):
    """
    Output dimensions for a given crop window, at the requested height.

    The aspect comes from TARGET_ASPECT_RATIO rather than from the window's own
    measured size, so every frame of every video lands on exactly the same
    output geometry even if the window size varies (which it does when zoom is
    enabled). Both dimensions are forced even for yuv420p.
    """
    aspect_w, aspect_h = config.TARGET_ASPECT_RATIO
    # Height is settled to an even value FIRST, then width is derived from it.
    # Deriving width from the requested (possibly odd) height and nudging
    # afterwards would size the frame against a height it no longer has.
    height = int(target_height)
    if height % 2:
        height += 1
    width = int(round(height * (aspect_w / aspect_h)))
    if width % 2:
        width += 1
    # With both dimensions forced even, an odd requested height cannot land on
    # the aspect exactly; the deviation is well under a pixel of ratio. Standard
    # heights (1920, 1280, 720) are even and come out exact.
    return width, height
