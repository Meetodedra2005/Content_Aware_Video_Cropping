"""
test_phase4_units.py
--------------------
Deterministic unit tests for the Phase 4 crop-window geometry.

Same rationale as the Phase 3 unit tests: these assert properties that must hold
for *every* window on *every* frame, which is exactly what real-footage testing
cannot prove. Two invariants matter most, because violating either produces a
corrupt render rather than merely poor framing:

    1. the window is always exactly TARGET_ASPECT_RATIO
    2. the window is always entirely inside the frame

Everything else here is about framing quality and the edge-clamping behaviour.

Usage:
    python test_phase4_units.py
"""

from __future__ import annotations
from contextlib import contextmanager

from cropping import CropWindowCalculator
import config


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


# ---------------------------------------------------------------------------
# 1. Invariants
# ---------------------------------------------------------------------------

FRAME_SHAPES = [
    ("720p 16:9", 1280, 720),
    ("1080p 16:9", 1920, 1080),
    ("4K 16:9", 3840, 2160),
    ("2.35:1 ultrawide", 3840, 1634),
    ("2.40:1 ultrawide", 3840, 1600),
    ("square", 1000, 1000),
    ("portrait source", 1080, 1920),
]


def test_aspect_ratio_always_exact():
    expected = config.TARGET_ASPECT_RATIO[0] / config.TARGET_ASPECT_RATIO[1]
    worst = 0.0
    worst_shape = ""
    for label, w, h in FRAME_SHAPES:
        calc = CropWindowCalculator(w, h)
        for cx, cy in [(0, 0), (w / 2, h / 2), (w, h), (-500, -500), (w * 2, h * 2)]:
            win = calc.build_window(cx, cy, w * 0.3, h * 0.3)
            err = abs(win.aspect_ratio - expected)
            if err > worst:
                worst, worst_shape = err, label
    check(
        "every window is exactly the target aspect ratio",
        worst < 1e-9,
        f"worst deviation {worst:.2e} ({worst_shape}), target {expected:.4f}",
    )


def test_window_always_inside_frame():
    """
    The invariant that protects the renderer: a window poking outside the frame
    would slice a smaller array than expected and corrupt the output.
    Deliberately hammered with absurd centres and target sizes.
    """
    violations = []
    for zoom in (False, True):
        with config_override(CROP_ZOOM_ENABLED=zoom):
            for label, w, h in FRAME_SHAPES:
                calc = CropWindowCalculator(w, h)
                for cx in (-9999, -1, 0, w * 0.5, w, w + 1, 9999):
                    for cy in (-9999, -1, 0, h * 0.5, h, h + 1, 9999):
                        for tw, th in [(1, 1), (w * 0.1, h * 0.1), (w, h), (w * 5, h * 5)]:
                            win = calc.build_window(cx, cy, tw, th)
                            if (win.x < -1e-6 or win.y < -1e-6
                                    or win.x + win.width > w + 1e-6
                                    or win.y + win.height > h + 1e-6):
                                violations.append((label, zoom, cx, cy, tw, th, win.bbox))
    check(
        "every window stays entirely inside the frame",
        not violations,
        f"{len(violations)} violations across "
        f"{len(FRAME_SHAPES)} frame shapes x 2 zoom modes"
        + (f" -- first: {violations[0]}" if violations else ""),
    )


def test_window_is_largest_possible_when_zoom_disabled():
    calc = CropWindowCalculator(1920, 1080)
    with config_override(CROP_ZOOM_ENABLED=False):
        tiny = calc.build_window(960, 540, 40, 40)
        huge = calc.build_window(960, 540, 1900, 1000)
    expected_w = 1080 * (9 / 16)
    check(
        "with zoom off the window is always the maximum size",
        abs(tiny.width - expected_w) < 1e-6 and abs(huge.width - expected_w) < 1e-6
        and abs(tiny.height - 1080) < 1e-6,
        f"a 40px target and a 1900px target both give {tiny.width:.1f}x{tiny.height:.1f} "
        f"(full frame height, best quality)",
    )


# ---------------------------------------------------------------------------
# 2. Edge clamping
# ---------------------------------------------------------------------------

def test_clamping_at_each_edge():
    calc = CropWindowCalculator(1920, 1080)
    with config_override(CROP_ZOOM_ENABLED=False):
        half_w = calc.max_window_width / 2.0
        left = calc.build_window(10, 540, 200, 400)
        right = calc.build_window(1910, 540, 200, 400)
        middle = calc.build_window(960, 540, 200, 400)
    check(
        "a subject at the left edge pins the window to x=0",
        left.clamped_x and abs(left.x) < 1e-6,
        f"requested centre 10 -> window x={left.x:.1f} (min legal centre {half_w:.1f})",
    )
    check(
        "a subject at the right edge pins the window to the right boundary",
        right.clamped_x and abs(right.x + right.width - 1920) < 1e-6,
        f"requested centre 1910 -> window right edge {right.x + right.width:.1f}",
    )
    check(
        "a centred subject is not reported as clamped",
        not middle.clamped_x and not middle.clamped_y,
        f"window x={middle.x:.1f}, no clamp flags",
    )


def test_full_height_window_never_clamps_vertically():
    """With zoom off the window is exactly frame height, so y is always 0."""
    calc = CropWindowCalculator(1920, 1080)
    with config_override(CROP_ZOOM_ENABLED=False):
        ys = {calc.build_window(960, cy, 200, 400).y for cy in (-500, 0, 540, 1080, 5000)}
    check(
        "a full-height window sits at y=0 regardless of target height",
        ys == {0.0},
        f"y values seen: {sorted(ys)}",
    )


def test_clamp_target_bbox_preserves_size():
    """
    The pre-smoothing clamp must move the target, not resize it -- the smoother
    tracks size separately and would otherwise see a spurious size change every
    time the subject approached an edge.
    """
    calc = CropWindowCalculator(1920, 1080)
    with config_override(CROP_ZOOM_ENABLED=False):
        original = (10.0, 200.0, 210.0, 600.0)  # 200x400, hard against the left
        clamped, was_clamped_x, _ = calc.clamp_target_bbox(original)
    ow = original[2] - original[0]
    oh = original[3] - original[1]
    cw = clamped[2] - clamped[0]
    ch = clamped[3] - clamped[1]
    moved = abs(((clamped[0] + clamped[2]) / 2) - ((original[0] + original[2]) / 2))
    check(
        "clamping the target moves it without changing its size",
        abs(ow - cw) < 1e-6 and abs(oh - ch) < 1e-6 and moved > 1.0 and was_clamped_x,
        f"size {ow:.0f}x{oh:.0f} -> {cw:.0f}x{ch:.0f}, centre moved {moved:.1f}px, "
        f"clamp reported={was_clamped_x}",
    )


def test_clamped_target_is_a_fixed_point():
    """
    Clamping an already-clamped target must be a no-op. If it were not, the
    smoother would be chasing a target that kept shifting every frame while the
    subject stood still at the edge -- the exact edge jitter this ordering is
    designed to avoid.
    """
    calc = CropWindowCalculator(1920, 1080)
    with config_override(CROP_ZOOM_ENABLED=False):
        once, _, _ = calc.clamp_target_bbox((10.0, 200.0, 210.0, 600.0))
        twice, twice_clamped, _ = calc.clamp_target_bbox(once)
        thrice, _, _ = calc.clamp_target_bbox(twice)
    drift = max(abs(a - b) for a, b in zip(once, thrice))
    check(
        "clamping is idempotent (a settled edge target stops moving)",
        drift < 1e-9,
        f"drift after three clamps: {drift:.2e}px",
    )


# ---------------------------------------------------------------------------
# 3. Targets that do not fit
# ---------------------------------------------------------------------------

def test_oversized_target_is_reported_not_hidden():
    calc = CropWindowCalculator(1920, 1080)
    with config_override(CROP_ZOOM_ENABLED=False):
        wide = calc.build_window(960, 540, 1500, 400)   # far wider than a 607px window
        normal = calc.build_window(960, 540, 300, 400)
    check(
        "a target too wide for a 9:16 window is flagged, and still centred on",
        not wide.target_fits and normal.target_fits
        and abs(wide.center[0] - 960) < 1e-6,
        f"window is {calc.max_window_width:.0f}px wide, target was 1500px -> "
        f"target_fits={wide.target_fits}, still centred at x={wide.center[0]:.0f}",
    )


def test_zoom_respects_the_minimum_height_floor():
    calc = CropWindowCalculator(1920, 1080)
    with config_override(CROP_ZOOM_ENABLED=True, CROP_MIN_HEIGHT_FRACTION=0.6):
        face = calc.build_window(960, 540, 60, 80)  # a small face box
    floor = 0.6 * 1080
    check(
        "zoom will not shrink past CROP_MIN_HEIGHT_FRACTION on a tiny target",
        abs(face.height - floor) < 1e-6,
        f"an 80px target gives a {face.height:.0f}px window, not "
        f"{80 * 1.5:.0f}px (floor {floor:.0f}px)",
    )


def test_zoom_grows_the_window_for_a_wide_target():
    """A wide target must be accommodated by a TALLER window, since aspect is fixed."""
    calc = CropWindowCalculator(1920, 1080)
    with config_override(CROP_ZOOM_ENABLED=True, CROP_MIN_HEIGHT_FRACTION=0.3,
                         CROP_PADDING_FRACTION=0.0):
        narrow = calc.build_window(960, 540, 200, 400)
        wide = calc.build_window(960, 540, 500, 400)
    check(
        "a wider target produces a taller window (fixed aspect ratio)",
        wide.height > narrow.height and wide.width > narrow.width,
        f"target 200px wide -> window {narrow.width:.0f}x{narrow.height:.0f}; "
        f"500px wide -> {wide.width:.0f}x{wide.height:.0f}",
    )


def test_portrait_source_is_width_limited():
    """
    A source NARROWER than 9:16 cannot give a full-height window -- it is capped
    by width instead. (1080x1920 would be a bad test here: it is exactly 9:16, so
    the whole frame correctly is the window.)
    """
    exact = CropWindowCalculator(1080, 1920)       # exactly 9:16
    narrow = CropWindowCalculator(1080, 2400)      # 9:20, taller than the target
    check(
        "a source already at the target ratio uses the whole frame",
        abs(exact.max_window_width - 1080) < 1e-6
        and abs(exact.max_window_height - 1920) < 1e-6,
        f"1080x1920 -> window {exact.max_window_width:.0f}x{exact.max_window_height:.0f}",
    )
    check(
        "a source narrower than 9:16 is limited by frame width, not height",
        abs(narrow.max_window_width - 1080) < 1e-6 and narrow.max_window_height < 2400,
        f"1080x2400 -> window {narrow.max_window_width:.0f}x"
        f"{narrow.max_window_height:.0f} (height capped below 2400)",
    )


def test_to_int_is_slice_safe():
    """The rounded form must still fit the frame -- it is used to slice the array."""
    bad = []
    for label, w, h in FRAME_SHAPES:
        calc = CropWindowCalculator(w, h)
        for cx in (-50, 0.3, w / 3, w - 0.7, w + 50):
            win = calc.build_window(cx, h / 2, w * 0.2, h * 0.2)
            x, y, ww, hh = win.to_int()
            if x < 0 or y < 0 or x + ww > w or y + hh > h:
                bad.append((label, (x, y, ww, hh), (w, h)))
    check(
        "the integer window is still inside the frame after rounding",
        not bad,
        f"{len(bad)} out-of-bounds integer windows"
        + (f" -- first {bad[0]}" if bad else ""),
    )


# ---------------------------------------------------------------------------

TESTS = [
    ("Invariants", [
        test_aspect_ratio_always_exact,
        test_window_always_inside_frame,
        test_window_is_largest_possible_when_zoom_disabled,
        test_to_int_is_slice_safe,
    ]),
    ("Edge clamping", [
        test_clamping_at_each_edge,
        test_full_height_window_never_clamps_vertically,
        test_clamp_target_bbox_preserves_size,
        test_clamped_target_is_a_fixed_point,
    ]),
    ("Fit and zoom", [
        test_oversized_target_is_reported_not_hidden,
        test_zoom_respects_the_minimum_height_floor,
        test_zoom_grows_the_window_for_a_wide_target,
        test_portrait_source_is_width_limited,
    ]),
]


def main() -> int:
    print("Phase 4 unit tests -- 9:16 crop window geometry")
    print(f"(target aspect {config.TARGET_ASPECT_RATIO}, "
          f"zoom default {'on' if config.CROP_ZOOM_ENABLED else 'off'})\n")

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
