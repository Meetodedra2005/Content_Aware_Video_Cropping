"""
render.py
---------
Phase 5: the end-to-end entry point. Landscape video in, 9:16 portrait video
with the original audio out.

This is the command the project exists to provide:

    python render.py ../data/Dataset1/2FgBOgck_K0.mp4 -o ../output/final.mp4

Everything upstream is already built: ReframingPipeline yields a validated crop
window for every frame, and PortraitRenderer streams frames into FFmpeg while
mapping the source's audio across. This module wires the two together, verifies
the result, and reports what it did.

Verification is not optional here. A render can fail in ways that leave a
perfectly playable file -- audio silently dropped, duration drifting from the
source, a frame count that does not match what was read -- so the output is
probed after writing and any mismatch is reported rather than assumed away.

Usage:
    python render.py <input> -o <output>
    python render.py <input> -o <output> --mode cluster --zoom
    python render.py <input> -o <output> --max-seconds 20 --height 1280
    python render.py <input> -o <output> --crf 18 --preset slow
"""

from __future__ import annotations
import argparse
import os
import subprocess
import sys
import time
from typing import Optional

import config
from pipeline import ReframingPipeline
from renderer import (
    FFmpegNotFound,
    PortraitRenderer,
    RenderError,
    output_size_for,
    probe_source,
)


def crop_frame(frame, window):
    """Cut the crop window out of a frame (the window is guaranteed in-bounds)."""
    x, y, w, h = window.to_int()
    return frame[y:y + h, x:x + w]


def _probe(path: str, args: list) -> str:
    return subprocess.run(
        ["ffprobe", "-v", "error", *args, path],
        capture_output=True, text=True,
    ).stdout.strip()


def verify_output(output_path: str, source, frames_written: int, partial: bool,
                  expected_size: Optional[tuple] = None) -> list:
    """
    Check the rendered file really is what was asked for.

    Returns a list of human-readable problems; empty means the output passed.
    """
    problems = []

    if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
        return [f"output file is missing or empty: {output_path}"]

    v_codec = _probe(output_path, ["-select_streams", "v:0", "-show_entries",
                                   "stream=codec_name", "-of", "csv=p=0"])
    a_codec = _probe(output_path, ["-select_streams", "a:0", "-show_entries",
                                   "stream=codec_name", "-of", "csv=p=0"])
    pix = _probe(output_path, ["-select_streams", "v:0", "-show_entries",
                               "stream=pix_fmt", "-of", "csv=p=0"])
    rate = _probe(output_path, ["-select_streams", "v:0", "-show_entries",
                                "stream=r_frame_rate", "-of", "csv=p=0"])
    dims = _probe(output_path, ["-select_streams", "v:0", "-show_entries",
                                "stream=width,height", "-of", "csv=p=0"])
    packets = _probe(output_path, ["-select_streams", "v:0", "-count_packets",
                                   "-show_entries", "stream=nb_read_packets",
                                   "-of", "csv=p=0"])
    duration = _probe(output_path, ["-show_entries", "format=duration", "-of", "csv=p=0"])

    if v_codec != "h264":
        problems.append(f"video codec is {v_codec!r}, expected h264")
    if expected_size is not None:
        want = f"{expected_size[0]},{expected_size[1]}"
        if dims != want:
            problems.append(f"output is {dims.replace(',', 'x')!r}, expected "
                            f"{want.replace(',', 'x')!r}")
        else:
            aw, ah = config.TARGET_ASPECT_RATIO
            if abs(expected_size[0] / expected_size[1] - aw / ah) > 1e-6:
                problems.append(
                    f"output {expected_size[0]}x{expected_size[1]} is not "
                    f"{aw}:{ah}")
    if pix != "yuv420p":
        problems.append(f"pixel format is {pix!r}, expected yuv420p")
    if rate != source.frame_rate:
        problems.append(
            f"frame rate is {rate!r} but the source is {source.frame_rate!r} "
            f"-- audio will drift against video")

    if source.has_audio and not a_codec:
        problems.append("source has audio but the output has none")

    try:
        if int(packets) != frames_written:
            problems.append(
                f"output has {packets} video frames but {frames_written} were written")
    except ValueError:
        problems.append(f"could not read the output frame count (got {packets!r})")

    # Duration is only comparable to the source on a full render. Video and audio
    # stream lengths legitimately differ within a container, so the check is
    # deliberately loose -- it is looking for drift, not for exactness.
    if not partial and source.duration:
        try:
            out_dur = float(duration)
            drift = abs(out_dur - source.duration)
            if drift > 0.5:
                problems.append(
                    f"duration {out_dur:.3f}s differs from the source's "
                    f"{source.duration:.3f}s by {drift:.3f}s")
        except ValueError:
            problems.append(f"could not read the output duration (got {duration!r})")

    return problems


def render(
    video_path: str,
    output_path: str,
    max_seconds: Optional[float] = None,
    height: Optional[int] = None,
    crf: Optional[int] = None,
    preset: Optional[str] = None,
    include_audio: bool = True,
    quiet: bool = False,
) -> int:
    # FFmpeg reads the source (for its audio) while writing the output. If they
    # are the same file it truncates the input as it goes and destroys it --
    # measured: a 5s source became a corrupted 0.43s fragment. Verification does
    # catch the broken output, but only after the input is already gone, so the
    # check has to happen before anything is opened.
    if os.path.exists(output_path) and os.path.exists(video_path):
        if os.path.realpath(output_path) == os.path.realpath(video_path):
            print("ERROR: the output path is the same file as the input. "
                  "Rendering in place would destroy the source -- choose a "
                  "different -o path.")
            return 1
    elif os.path.realpath(output_path) == os.path.realpath(video_path):
        print("ERROR: the output path is the same file as the input.")
        return 1

    try:
        source = probe_source(video_path)
    except FFmpegNotFound as exc:
        print(f"ERROR: {exc}")
        return 1
    except FileNotFoundError:
        print(f"ERROR: input not found: {video_path}")
        return 1

    # ReframingPipeline holds a VideoCapture, so it is opened inside a `with`
    # from the very start -- constructing the renderer afterwards can raise, and
    # anything between an unguarded open and the encode loop would leak the
    # handle.
    with ReframingPipeline(video_path) as pipe:
        return _render_with(pipe, source, output_path, max_seconds, height,
                            crf, preset, include_audio, quiet)


def _render_with(pipe, source, output_path, max_seconds, height, crf, preset,
                 include_audio, quiet) -> int:
    out_w, out_h = output_size_for(
        pipe.cropper.max_window_width,
        pipe.cropper.max_window_height,
        height if height is not None else config.OUTPUT_HEIGHT,
    )

    partial = max_seconds is not None
    max_frames = int(max_seconds * pipe.fps) if partial else None

    renderer = PortraitRenderer(
        source=source,
        output_path=output_path,
        out_width=out_w,
        out_height=out_h,
        include_audio=include_audio,
        # Only trim audio when rendering a slice; on a full render the source's
        # audio is often legitimately longer than its video and must be kept.
        trim_audio_to_video=partial,
        crf=crf,
        preset=preset,
    )

    print(f"Rendering {os.path.basename(source.path)} -> {output_path}")
    print(f"  source : {pipe.describe()}")
    print(f"  output : {renderer.describe()}")
    print(f"  mode   : {config.CROP_MODE}"
          f"{', zoom on' if config.CROP_ZOOM_ENABLED else ''}")
    if partial:
        print(f"  limit  : first {max_seconds:g}s (audio trimmed to match)")
    print()

    started = time.perf_counter()
    try:
        with renderer:
            for frame, fc in pipe.frames(max_frames=max_frames):
                renderer.write(crop_frame(frame, fc.window))
                if not quiet and renderer.frames_written % 200 == 0:
                    done = renderer.frames_written
                    total = max_frames or pipe.total_frames
                    pct = f" ({done / total * 100:5.1f}%)" if total else ""
                    print(f"  ... {done} frames{pct}", flush=True)
    except RenderError as exc:
        print(f"\nERROR: {exc}")
        return 1
    finally:
        pipe.close()

    elapsed = time.perf_counter() - started
    written = renderer.frames_written

    if written == 0:
        print("ERROR: no frames were rendered (could the video be decoded?)")
        return 1

    print(f"\nEncoded {written} frames in {elapsed:.1f}s "
          f"({written / elapsed:.1f} fps, "
          f"{elapsed / (written / pipe.fps):.1f}x realtime)")

    problems = verify_output(output_path, source, written, partial,
                             expected_size=(out_w, out_h))
    print("\nVERIFICATION")
    if problems:
        for p in problems:
            print(f"  FAIL  {p}")
        print("\nThe file was written but did not pass verification.")
        return 1

    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    out_dur = _probe(output_path, ["-show_entries", "format=duration", "-of", "csv=p=0"])
    print(f"  OK  H.264 / yuv420p, {out_w}x{out_h}")
    print(f"  OK  frame rate {source.frame_rate} matches source (no drift)")
    print(f"  OK  {written} frames written and present in the output")
    if source.has_audio and include_audio:
        print(f"  OK  audio present "
              f"({'copied' if source.can_copy_audio else 're-encoded'} "
              f"from {source.audio_codec})")
    elif not source.has_audio:
        print("  --  source had no audio track")
    else:
        print("  --  audio omitted at your request")
    if not partial and source.duration:
        print(f"  OK  duration {float(out_dur):.3f}s vs source {source.duration:.3f}s")

    print(f"\nWrote {output_path} ({size_mb:.1f} MB)")
    print("\nSubject framing was validated separately -- run test_cropping.py on "
          "this input to see containment and stability metrics.")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(
        description="Reframe a landscape video to 9:16 portrait, keeping the audio.")
    p.add_argument("video", help="input video")
    p.add_argument("-o", "--output", required=True, help="output .mp4 path")
    p.add_argument("--mode", choices=["dominant", "cluster"],
                   help="dominant follows one subject; cluster frames interacting subjects together")
    p.add_argument("--zoom", action="store_true",
                   help="allow the crop to zoom in for tighter framing (costs sharpness)")
    p.add_argument("--max-seconds", type=float, default=None,
                   help="render only the first N seconds")
    p.add_argument("--height", type=int, default=None,
                   help=f"output height (default {config.OUTPUT_HEIGHT}); width follows 9:16")
    p.add_argument("--crf", type=int, default=None,
                   help=f"H.264 quality, lower is better (default {config.H264_CRF})")
    p.add_argument("--preset", default=None,
                   help=f"x264 preset (default {config.H264_PRESET})")
    p.add_argument("--no-audio", action="store_true", help="render without audio")
    p.add_argument("--quiet", action="store_true", help="suppress progress output")
    args = p.parse_args()

    if args.mode:
        config.CROP_MODE = args.mode
    if args.zoom:
        config.CROP_ZOOM_ENABLED = True

    if not os.path.exists(args.video):
        print(f"ERROR: input not found: {args.video}")
        return 1

    return render(
        video_path=args.video,
        output_path=args.output,
        max_seconds=args.max_seconds,
        height=args.height,
        crf=args.crf,
        preset=args.preset,
        include_audio=not args.no_audio,
        quiet=args.quiet,
    )


if __name__ == "__main__":
    sys.exit(main())
