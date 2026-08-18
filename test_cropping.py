"""
test_cropping.py
----------------
Phase 4 validation on real footage.

Runs the full pipeline (detection -> scoring -> selection -> smoothing ->
9:16 window) over a video and checks two things:

  * **Invariants**, on every single frame -- the window is exactly 9:16 and
    entirely inside the frame. These are hard failures: a violation means the
    Phase 5 renderer would slice a wrong-sized array and corrupt the output.

  * **Framing behaviour** -- how often the window is pinned against a frame
    edge, how often the target is too wide to fit, and how far the window moves
    per *frame* (Phase 3 measured movement per decision; now that smoothing runs
    every frame, per-frame movement is what the viewer actually sees).

Two optional outputs:

    --debug-video   the source frame with the 9:16 window drawn on it
    --preview       the actual cropped portrait video

The preview is silent. Muxing the original audio is Phase 5's job -- OpenCV's
VideoWriter cannot carry an audio stream at all.

Usage:
    python test_cropping.py ../data/Dataset1/2FgBOgck_K0.mp4
    python test_cropping.py <video> --preview ../output/preview.mp4 --max-seconds 15
    python test_cropping.py <video> --zoom --mode cluster --debug-video ../output/dbg.mp4
"""

from __future__ import annotations
import argparse
import math
import os
import sys
from typing import List, Optional

import cv2

from pipeline import ReframingPipeline
import config


DEBUG_MAX_WIDTH = 1280
PREVIEW_HEIGHT = 1280  # portrait preview output height (width follows the aspect)


def draw_debug_overlay(frame, fc):
    """Source frame annotated with the candidates, the target, and the 9:16 window."""
    vis = frame.copy()

    if fc.selection is not None:
        member_ids = {id(m) for m in fc.selection.members}
        for s in fc.scored:
            if s is fc.selection.primary:
                continue
            x1, y1, x2, y2 = [int(v) for v in s.candidate.bbox]
            colour = (0, 220, 220) if id(s) in member_ids else (120, 120, 120)
            cv2.rectangle(vis, (x1, y1), (x2, y2), colour, 1)

        px1, py1, px2, py2 = [int(v) for v in fc.selection.primary.candidate.bbox]
        cv2.rectangle(vis, (px1, py1), (px2, py2), (0, 230, 0), 2)

    # The smoothed target region (what the window is built around).
    sx1, sy1, sx2, sy2 = [int(v) for v in fc.smoothed.bbox]
    cv2.rectangle(vis, (sx1, sy1), (sx2, sy2), (255, 160, 0), 1)

    # The actual 9:16 crop window -- thick, and red when pinned to an edge.
    w = fc.window
    pinned = fc.target_clamped_x or fc.target_clamped_y or w.clamped_x or w.clamped_y
    colour = (0, 80, 255) if pinned else (255, 255, 255)
    x, y, ww, hh = w.to_int()
    cv2.rectangle(vis, (x, y), (x + ww, y + hh), colour, 3)

    flags = []
    if fc.target_clamped_x:
        flags.append("CLAMP-X")
    if fc.target_clamped_y:
        flags.append("CLAMP-Y")
    if w.clamped_x or w.clamped_y:
        flags.append("WINDOW-RESCUE")
    if not w.target_fits:
        flags.append("TARGET-WIDER-THAN-WINDOW")
    if fc.switched:
        flags.append("SWITCH")

    banner = f"9:16 {ww}x{hh} @ ({x},{y})  {' '.join(flags)}"
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(vis, banner[:150], (8, 18), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def crop_frame(frame, window):
    """Cut the window out of the frame. Relies on the always-inside-frame invariant."""
    x, y, w, h = window.to_int()
    return frame[y:y + h, x:x + w]


def run(video_path: str, max_seconds: Optional[float], debug_video: Optional[str],
        preview: Optional[str], quiet: bool) -> int:
    try:
        pipe = ReframingPipeline(video_path)
    except IOError as exc:
        print(f"ERROR: {exc}")
        return 1

    print(f"Phase 4 crop windows on {os.path.basename(video_path)}")
    print(f"  {pipe.describe()}")
    print(f"  crop mode     : {config.CROP_MODE}")
    print()

    max_frames = int(max_seconds * pipe.fps) if max_seconds else None

    debug_writer = preview_writer = None
    debug_scale = 1.0

    violations: List[str] = []
    clamped_x = clamped_y = not_fitting = 0        # pre-smoothing (the real signal)
    window_clamped = 0                              # post-smoothing safety net
    # Eased motion and hard cuts are measured separately. A cut deliberately
    # bypasses the pan speed limit, so folding it into the same "max step"
    # figure would report a correct subject switch as a smoothing failure.
    steps: List[float] = []
    cut_steps: List[float] = []
    widths = set()
    # The metric that actually matters: did the window contain the subject we
    # chose to follow? Every other number here can look healthy while the crop
    # quietly frames empty space.
    subject_frames = 0
    subject_center_in = 0
    subject_fully_in = 0
    has_vertical_freedom = False
    prev_center = None
    expected_aspect = config.TARGET_ASPECT_RATIO[0] / config.TARGET_ASPECT_RATIO[1]

    try:
        for frame, fc in pipe.frames(max_frames=max_frames):
            w = fc.window

            # -- invariants, checked on EVERY frame --------------------------
            if abs(w.aspect_ratio - expected_aspect) > 1e-6:
                violations.append(
                    f"frame {fc.frame_index}: aspect {w.aspect_ratio:.6f} != {expected_aspect:.6f}")
            if (w.x < -1e-6 or w.y < -1e-6
                    or w.x + w.width > pipe.frame_width + 1e-6
                    or w.y + w.height > pipe.frame_height + 1e-6):
                violations.append(
                    f"frame {fc.frame_index}: window {w.bbox} outside "
                    f"{pipe.frame_width}x{pipe.frame_height}")
            cropped = crop_frame(frame, w)
            ix, iy, iw, ih = w.to_int()
            if cropped.shape[0] != ih or cropped.shape[1] != iw:
                violations.append(
                    f"frame {fc.frame_index}: slice gave {cropped.shape[1]}x{cropped.shape[0]}, "
                    f"expected {iw}x{ih}")

            # -- behaviour metrics -------------------------------------------
            clamped_x += int(fc.target_clamped_x)
            clamped_y += int(fc.target_clamped_y)
            window_clamped += int(w.clamped_x or w.clamped_y)
            not_fitting += int(not w.target_fits)
            widths.add(round(w.width, 1))
            if w.height < pipe.frame_height - 1e-6:
                has_vertical_freedom = True

            if fc.selection is not None:
                sx1, sy1, sx2, sy2 = fc.selection.primary.candidate.bbox
                scx, scy = (sx1 + sx2) / 2.0, (sy1 + sy2) / 2.0
                subject_frames += 1
                if (w.x <= scx <= w.x + w.width) and (w.y <= scy <= w.y + w.height):
                    subject_center_in += 1
                if (sx1 >= w.x and sx2 <= w.x + w.width
                        and sy1 >= w.y and sy2 <= w.y + w.height):
                    subject_fully_in += 1

            cx, cy = w.center
            if prev_center is not None:
                step = math.hypot(cx - prev_center[0], cy - prev_center[1])
                (cut_steps if fc.smoothed.cut else steps).append(step)
            prev_center = (cx, cy)

            if not quiet and fc.is_decision_frame and fc.selection is not None:
                marker = "  <-- SWITCH" if fc.switched else ""
                print(f"[{fc.frame_index:6d}] t={fc.time_ms / 1000:6.2f}s "
                      f"window=({ix:5d},{iy:4d}) {iw}x{ih} "
                      f"{'CLAMPED' if (fc.target_clamped_x or fc.target_clamped_y) else '       '} "
                      f"{'OVERFLOW' if not w.target_fits else '        '}{marker}")

            # -- optional outputs --------------------------------------------
            if debug_video and debug_writer is None:
                os.makedirs(os.path.dirname(os.path.abspath(debug_video)), exist_ok=True)
                debug_scale = min(1.0, DEBUG_MAX_WIDTH / pipe.frame_width)
                size = (int(pipe.frame_width * debug_scale), int(pipe.frame_height * debug_scale))
                debug_writer = cv2.VideoWriter(
                    debug_video, cv2.VideoWriter_fourcc(*"mp4v"), pipe.fps, size)
                if not debug_writer.isOpened():
                    print(f"WARNING: could not open debug writer {debug_video}")
                    debug_writer, debug_video = None, None

            if debug_writer is not None:
                vis = draw_debug_overlay(frame, fc)
                if debug_scale != 1.0:
                    vis = cv2.resize(vis, (int(pipe.frame_width * debug_scale),
                                           int(pipe.frame_height * debug_scale)),
                                     interpolation=cv2.INTER_AREA)
                debug_writer.write(vis)

            if preview:
                out_h = PREVIEW_HEIGHT
                out_w = int(round(out_h * expected_aspect))
                out_w -= out_w % 2  # even dimensions keep encoders happy
                if preview_writer is None:
                    os.makedirs(os.path.dirname(os.path.abspath(preview)), exist_ok=True)
                    preview_writer = cv2.VideoWriter(
                        preview, cv2.VideoWriter_fourcc(*"mp4v"), pipe.fps, (out_w, out_h))
                    if not preview_writer.isOpened():
                        print(f"WARNING: could not open preview writer {preview}")
                        preview_writer, preview = None, None
                if preview_writer is not None:
                    preview_writer.write(
                        cv2.resize(cropped, (out_w, out_h), interpolation=cv2.INTER_AREA))
    finally:
        pipe.close()
        if debug_writer is not None:
            debug_writer.release()
        if preview_writer is not None:
            preview_writer.release()

    # -- report -------------------------------------------------------------
    n = pipe.frames_processed
    print("\n" + "=" * 72)
    print("PHASE 4 SUMMARY")
    print("=" * 72)
    print(f"frames processed        : {n}")
    print(f"crop decisions          : {pipe.decisions_made}")
    print(f"subject switches        : {pipe.selector.switch_count}")
    if pipe.frames_without_target:
        print(f"frames before first hit : {pipe.frames_without_target} (centred fallback)")

    print("\nINVARIANTS")
    if violations:
        print(f"  *** {len(violations)} VIOLATION(S) ***")
        for v in violations[:10]:
            print(f"    {v}")
        if len(violations) > 10:
            print(f"    ... and {len(violations) - 10} more")
    else:
        print(f"  aspect ratio exactly {expected_aspect:.4f}  : OK on all {n} frames")
        print(f"  window inside frame bounds        : OK on all {n} frames")
        print(f"  slice returns expected dimensions : OK on all {n} frames")

    if n:
        print("\nFRAMING")
        if len(widths) == 1:
            only = next(iter(widths))
            print(f"  window width          : {only:.1f}px fixed "
                  f"({only / pipe.frame_width * 100:.1f}% of frame width)")
        else:
            lo, hi = min(widths), max(widths)
            print(f"  window width          : {lo:.1f} - {hi:.1f}px "
                  f"({lo / pipe.frame_width * 100:.1f}% - "
                  f"{hi / pipe.frame_width * 100:.1f}% of frame width), "
                  f"{len(widths)} distinct values")
        print(f"  pinned to left/right  : {clamped_x}/{n} frames ({clamped_x / n * 100:.1f}%)")
        if has_vertical_freedom:
            print(f"  pinned to top/bottom  : {clamped_y}/{n} frames ({clamped_y / n * 100:.1f}%)")
        else:
            # A full-height window has exactly one legal vertical position, so
            # "the desired centre was moved" is true on essentially every frame
            # and carries no information. Reported as n/a rather than as a
            # meaningless 100%.
            print("  pinned to top/bottom  : n/a -- window is full frame height, "
                  "so vertical position is fixed")
        print(f"  post-smoothing rescue : {window_clamped}/{n} frames "
              f"({window_clamped / n * 100:.1f}%) -- should stay near 0; the "
              f"pre-smoothing clamp is meant to do this work")
        print(f"  target wider than win : {not_fitting}/{n} frames "
              f"({not_fitting / n * 100:.1f}%)")

    if subject_frames:
        print("\nSUBJECT CONTAINMENT (does the crop actually frame the subject?)")
        print(f"  subject centre inside : {subject_center_in}/{subject_frames} "
              f"({subject_center_in / subject_frames * 100:.1f}%)")
        print(f"  subject fully inside  : {subject_fully_in}/{subject_frames} "
              f"({subject_fully_in / subject_frames * 100:.1f}%)  "
              f"-- can be low legitimately: a wide body/cluster box does not fit "
              f"a 9:16 window")

    if steps:
        mean_step = sum(steps) / len(steps)
        max_step = max(steps)
        per_frame_limit = (config.MAX_PAN_SPEED_FRACTION_PER_SEC
                           * pipe.frame_width / pipe.fps)
        frozen = sum(1 for s in steps if s < 1e-9)
        print("\nMOTION (per frame, not per decision)")
        print(f"  eased centre step     : mean {mean_step:6.3f} px, max {max_step:7.3f} px")
        print(f"  as % of frame width   : mean {mean_step / pipe.frame_width * 100:5.3f}%, "
              f"max {max_step / pipe.frame_width * 100:5.3f}%")
        print(f"  pan speed limit       : {per_frame_limit:.2f} px/frame "
              f"({'respected' if max_step <= per_frame_limit + 1e-6 else '*** EXCEEDED ***'})")
        print(f"  frames fully still    : {frozen}/{len(steps)} ({frozen / len(steps) * 100:.0f}%)")
        if cut_steps:
            print(f"  hard cuts (exempt)    : {len(cut_steps)}, max {max(cut_steps):.1f} px "
                  f"-- intentional jumps (initial subject acquisition, or a "
                  f"hysteresis-confirmed switch)")

    if debug_video:
        print(f"\ndebug overlay written   : {debug_video}")
    if preview:
        print(f"portrait preview written: {preview}  (silent -- audio is Phase 5)")
    print()

    return 1 if violations else 0


def main() -> int:
    p = argparse.ArgumentParser(description="Phase 4 crop window validation")
    p.add_argument("video", nargs="?", default="../data/synthetic_test.mp4")
    p.add_argument("--mode", choices=["dominant", "cluster"])
    p.add_argument("--zoom", action="store_true", help="enable dynamic zoom (CROP_ZOOM_ENABLED)")
    p.add_argument("--max-seconds", type=float, default=None)
    p.add_argument("--debug-video", default=None)
    p.add_argument("--preview", default=None, help="write the cropped portrait video (silent)")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()

    if args.mode:
        config.CROP_MODE = args.mode
    if args.zoom:
        config.CROP_ZOOM_ENABLED = True

    if not os.path.exists(args.video):
        print(f"ERROR: video not found: {args.video}")
        return 1

    return run(args.video, args.max_seconds, args.debug_video, args.preview, args.quiet)


if __name__ == "__main__":
    sys.exit(main())
