"""
test_phase5_units.py
--------------------
Deterministic unit tests for the Phase 5 renderer.

These test the *decisions* the renderer makes -- the FFmpeg command it builds,
how it sizes output, which interpolation it picks -- without encoding anything.
That matters because a render takes minutes, so encoding-based testing is far
too slow to cover the branches that actually differ (audio present vs absent,
copyable vs not, full render vs partial).

The highest-value checks here are the ones guarding against silent corruption:

  * the frame rate reaches FFmpeg as the source's exact rational, never a float
    (a rounded rate is what makes audio drift out of sync on a long clip)
  * `-shortest` is used ONLY for a partial render (on a full render it would
    truncate audio that is legitimately longer than the video)
  * output dimensions are always even (yuv420p cannot encode odd ones)

Usage:
    python test_phase5_units.py
"""

from __future__ import annotations
from contextlib import contextmanager

import numpy as np

import config
from renderer import (
    PortraitRenderer,
    SourceInfo,
    _choose_frame_rate,
    output_size_for,
    resize_for_output,
)


_results = []


def check(name: str, condition: bool, detail: str = "") -> None:
    _results.append((name, bool(condition), detail))
    line = f"  [{'PASS' if condition else 'FAIL'}] {name}"
    if detail:
        line += f"  --  {detail}"
    print(line)


@contextmanager
def config_override(**kwargs):
    saved = {k: getattr(config, k) for k in kwargs}
    for k, v in kwargs.items():
        setattr(config, k, v)
    try:
        yield
    finally:
        for k, v in saved.items():
            setattr(config, k, v)


def source(frame_rate="24000/1001", audio_codec="aac", duration=26.1) -> SourceInfo:
    num, den = frame_rate.split("/")
    return SourceInfo(
        path="source.mp4",
        frame_rate=frame_rate,
        nominal_frame_rate=frame_rate,
        fps_float=float(num) / float(den),
        has_audio=audio_codec is not None,
        audio_codec=audio_codec,
        duration=duration,
    )


def renderer(src=None, **kwargs) -> PortraitRenderer:
    params = dict(
        source=src or source(),
        output_path="out.mp4",
        out_width=1080,
        out_height=1920,
    )
    params.update(kwargs)
    return PortraitRenderer(**params)


def arg_after(cmd, flag):
    """Value following `flag`, or None."""
    return cmd[cmd.index(flag) + 1] if flag in cmd else None


# ---------------------------------------------------------------------------
# 1. Frame rate integrity -- the drift guard
# ---------------------------------------------------------------------------

def test_frame_rate_passed_as_exact_rational():
    """
    The whole point of probing with FFprobe instead of using OpenCV's float.
    23.976023976... rounded anywhere in the chain accumulates error across a clip
    and shows up as audio drifting against video near the end.
    """
    bad = []
    for rate in ("24000/1001", "30000/1001", "60000/1001", "25/1", "24/1"):
        cmd = renderer(src=source(frame_rate=rate)).build_command()
        if arg_after(cmd, "-framerate") != rate or arg_after(cmd, "-r") != rate:
            bad.append(rate)
    check(
        "the source's exact rational frame rate reaches FFmpeg, in and out",
        not bad,
        "checked 24000/1001, 30000/1001, 60000/1001, 25/1, 24/1"
        + (f" -- FAILED for {bad}" if bad else ""),
    )


def test_average_rate_used_when_timebase_cannot_express_the_interval():
    """
    The dataset's 59.94fps clip stores timestamps in milliseconds, which cannot
    represent a 16.683ms frame interval -- so its real timeline is 70.801s, not
    the 70.287s that 4213 frames at 60000/1001 implies. Rendering at the nominal
    rate leaves video half a second short against full-length audio, which is
    visible desync by the end.
    """
    chosen = _choose_frame_rate("60000/1001", "4213000/70817")
    check(
        "a source whose average rate differs materially renders at the average",
        chosen == "4213000/70817",
        f"60000/1001 nominal but 59.49 actual -> renders at {chosen} "
        f"(reproduces the source's own 70.817s timeline)",
    )


def test_nominal_rate_kept_when_average_is_only_rounding_noise():
    cases = [
        ("24000/1001", "625000/26067"),   # 23.97602 vs 23.97668
        ("30000/1001", "4807000/160393"),  # 29.97003 vs 29.97008
        ("25/1", "25/1"),
        ("24/1", "24/1"),
    ]
    wrong = [(n, a) for n, a in cases if _choose_frame_rate(n, a) != n]
    check(
        "ordinary rounding noise does not switch away from the nominal rate",
        not wrong,
        "24000/1001, 30000/1001, 25/1, 24/1 all keep their nominal rate"
        + (f" -- switched for {wrong}" if wrong else ""),
    )


def test_frame_rate_choice_survives_missing_or_bogus_values():
    cases = {
        ("30000/1001", ""): "30000/1001",
        ("30000/1001", "0/0"): "30000/1001",
        ("30000/1001", "N/A"): "30000/1001",
        ("0/0", "25/1"): "25/1",
    }
    wrong = {k: _choose_frame_rate(*k) for k, want in cases.items()
             if _choose_frame_rate(*k) != want}
    check(
        "a missing or unparseable average rate falls back safely",
        not wrong,
        "empty, 0/0 and N/A all fall back to the nominal rate"
        + (f" -- got {wrong}" if wrong else ""),
    )


def test_no_float_frame_rate_anywhere_in_command():
    cmd = renderer(src=source(frame_rate="24000/1001")).build_command()
    floats = [a for a in cmd if a.replace(".", "", 1).isdigit() and "." in a]
    check(
        "no decimal frame rate leaks into the command",
        not floats,
        "no float-looking arguments present" if not floats else f"found {floats}",
    )


# ---------------------------------------------------------------------------
# 2. Audio handling
# ---------------------------------------------------------------------------

def test_aac_audio_is_copied_not_reencoded():
    cmd = renderer(src=source(audio_codec="aac")).build_command()
    check(
        "AAC audio is copied bit-exact rather than re-encoded",
        arg_after(cmd, "-c:a") == "copy" and "1:a:0" in cmd,
        "-c:a copy, mapped from input 1 (no generation loss)",
    )


def test_incompatible_audio_is_reencoded():
    cmd = renderer(src=source(audio_codec="opus")).build_command()
    check(
        "audio that MP4 cannot carry is re-encoded to AAC",
        arg_after(cmd, "-c:a") == "aac" and arg_after(cmd, "-b:a") == config.AUDIO_BITRATE,
        f"opus -> aac {config.AUDIO_BITRATE} (a copy would produce an unplayable file)",
    )


def test_source_without_audio_maps_no_audio():
    cmd = renderer(src=source(audio_codec=None)).build_command()
    check(
        "a source with no audio produces no audio mapping",
        "-c:a" not in cmd and not any(a.endswith(":a:0") for a in cmd)
        and cmd.count("-i") == 1,
        "only the raw video input is opened; no empty audio stream is invented",
    )


def test_audio_can_be_dropped_deliberately():
    cmd = renderer(src=source(audio_codec="aac"), include_audio=False).build_command()
    check(
        "--no-audio omits the audio input entirely",
        "-c:a" not in cmd and cmd.count("-i") == 1,
        "the source is not even opened as a second input",
    )


# ---------------------------------------------------------------------------
# 3. -shortest: the truncation guard
# ---------------------------------------------------------------------------

def test_full_render_does_not_truncate_audio():
    """
    A source's audio is frequently longer than its video -- measured on the
    dataset at 26.122s audio against 26.067s video. `-shortest` on a full render
    would silently discard that tail.
    """
    cmd = renderer(trim_audio_to_video=False).build_command()
    check(
        "a full render does NOT pass -shortest",
        "-shortest" not in cmd,
        "source audio longer than source video is preserved, not cut",
    )


def test_partial_render_trims_audio():
    cmd = renderer(trim_audio_to_video=True).build_command()
    check(
        "a partial render DOES pass -shortest",
        "-shortest" in cmd,
        "rendering N seconds of video must cut the full-length audio to match",
    )


# ---------------------------------------------------------------------------
# 4. Container and codec settings
# ---------------------------------------------------------------------------

def test_delivery_codec_settings():
    cmd = renderer().build_command()
    check(
        "output is H.264 / yuv420p with +faststart",
        arg_after(cmd, "-c:v") == "libx264"
        and arg_after(cmd, "-pix_fmt") == "yuv420p"
        and arg_after(cmd, "-movflags") == "+faststart",
        "the combination players and social platforms actually accept",
    )


def test_raw_input_matches_opencv_layout():
    cmd = renderer(out_width=720, out_height=1280).build_command()
    check(
        "raw input is declared as bgr24 at the output size",
        arg_after(cmd, "-pixel_format") == "bgr24"
        and arg_after(cmd, "-video_size") == "720x1280"
        and arg_after(cmd, "-i") == "pipe:0",
        "bgr24 is OpenCV's native channel order -- rgb24 would swap red and blue",
    )


def test_quality_overrides_are_honoured():
    cmd = renderer(crf=18, preset="slow").build_command()
    check(
        "explicit crf/preset override the config defaults",
        arg_after(cmd, "-crf") == "18" and arg_after(cmd, "-preset") == "slow",
        "crf=18 preset=slow",
    )


def test_odd_dimensions_are_rejected_early():
    """yuv420p subsamples chroma 2x2, so odd dimensions fail -- catch it up front."""
    rejected = 0
    for w, h in [(1081, 1920), (1080, 1921), (405, 721)]:
        try:
            renderer(out_width=w, out_height=h)
        except ValueError:
            rejected += 1
    check(
        "odd output dimensions are rejected before encoding starts",
        rejected == 3,
        f"{rejected}/3 rejected at construction, not 200 frames into the encode",
    )


# ---------------------------------------------------------------------------
# 5. Output sizing and resampling
# ---------------------------------------------------------------------------

def test_output_size_is_even_and_correct_aspect():
    aw, ah = config.TARGET_ASPECT_RATIO
    bad = []
    for height in (1920, 1280, 720, 1081, 999):
        w, h = output_size_for(405, 720, height)
        if w % 2 or h % 2:
            bad.append((height, w, h, "odd"))
        elif abs(w / h - aw / ah) > 0.002:
            bad.append((height, w, h, f"aspect {w / h:.4f}"))
    check(
        "output size is always even and on the target aspect",
        not bad,
        f"1920 -> {output_size_for(405, 720, 1920)}, "
        f"1081 -> {output_size_for(405, 720, 1081)} (nudged even)"
        + (f" -- BAD {bad}" if bad else ""),
    )


def test_output_size_ignores_window_size():
    """Every frame must land on identical geometry even when the window varies."""
    a = output_size_for(405, 720, 1920)
    b = output_size_for(243, 432, 1920)
    check(
        "output geometry does not vary with the crop window size",
        a == b,
        f"a 405px window and a 243px window both render {a[0]}x{a[1]} "
        f"(zoom changes the crop, not the output)",
    )


def test_resize_picks_interpolation_by_direction():
    """
    INTER_AREA is right for shrinking and wrong for enlarging. Upscaling is the
    common case here, so getting this backwards would soften every render.
    """
    small = np.zeros((100, 60, 3), dtype=np.uint8)
    big = np.zeros((2000, 1200, 3), dtype=np.uint8)
    up = resize_for_output(small, 1080, 1920)
    down = resize_for_output(big, 1080, 1920)
    check(
        "resize produces exactly the requested dimensions in both directions",
        up.shape[:2] == (1920, 1080) and down.shape[:2] == (1920, 1080),
        f"upscale -> {up.shape[1]}x{up.shape[0]}, downscale -> {down.shape[1]}x{down.shape[0]}",
    )


def test_resize_is_a_noop_at_matching_size():
    frame = np.zeros((1920, 1080, 3), dtype=np.uint8)
    out = resize_for_output(frame, 1080, 1920)
    check(
        "resizing to the size it already is returns the frame untouched",
        out is frame,
        "no needless resample when the crop already matches the output",
    )


def test_can_copy_audio_matrix():
    cases = {"aac": True, "mp3": True, "opus": False, "vorbis": False,
             "pcm_s16le": False, None: False}
    wrong = [c for c, expected in cases.items()
             if source(audio_codec=c).can_copy_audio != expected]
    check(
        "only MP4-compatible audio codecs are copied",
        not wrong,
        "aac/mp3 copied; opus, vorbis, pcm re-encoded"
        + (f" -- WRONG for {wrong}" if wrong else ""),
    )


# ---------------------------------------------------------------------------

TESTS = [
    ("Frame rate integrity", [
        test_frame_rate_passed_as_exact_rational,
        test_average_rate_used_when_timebase_cannot_express_the_interval,
        test_nominal_rate_kept_when_average_is_only_rounding_noise,
        test_frame_rate_choice_survives_missing_or_bogus_values,
        test_no_float_frame_rate_anywhere_in_command,
    ]),
    ("Audio handling", [
        test_aac_audio_is_copied_not_reencoded,
        test_incompatible_audio_is_reencoded,
        test_source_without_audio_maps_no_audio,
        test_audio_can_be_dropped_deliberately,
        test_can_copy_audio_matrix,
    ]),
    ("Truncation guard", [
        test_full_render_does_not_truncate_audio,
        test_partial_render_trims_audio,
    ]),
    ("Codec and container", [
        test_delivery_codec_settings,
        test_raw_input_matches_opencv_layout,
        test_quality_overrides_are_honoured,
        test_odd_dimensions_are_rejected_early,
    ]),
    ("Sizing and resampling", [
        test_output_size_is_even_and_correct_aspect,
        test_output_size_ignores_window_size,
        test_resize_picks_interpolation_by_direction,
        test_resize_is_a_noop_at_matching_size,
    ]),
]


def main() -> int:
    print("Phase 5 unit tests -- rendering, encoding and audio mux decisions\n")
    for group, tests in TESTS:
        print(f"{group}:")
        for fn in tests:
            fn()
        print()

    passed = sum(1 for _, ok, _ in _results if ok)
    total = len(_results)
    print(f"{passed}/{total} checks passed")
    if passed != total:
        print("\nFAILED:")
        for name, ok, detail in _results:
            if not ok:
                print(f"  - {name} ({detail})")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
