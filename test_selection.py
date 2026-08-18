"""
test_selection.py
-----------------
Phase 3 validation harness on real footage.

Runs the full pipeline as far as Phase 3 goes -- detection and tracking every
frame, scoring every frame, then a crop *decision* every
FRAME_SAMPLE_INTERVAL_MS through SubjectSelector and CropTargetSmoother -- and
reports both a per-decision log and summary metrics.

The metrics are the point. "The crop looks smoother" is not a validation, so
this prints:

  * subject switches      -- how often the followed subject changed. On
                             single-subject footage this should be ~0; a high
                             number means hysteresis is mistuned.
  * stabilisation ratio   -- smoothed crop travel / raw target travel. Lower
                             means more jitter was absorbed. ~1.0 would mean
                             smoothing is doing nothing.
  * mean/max step         -- per-decision crop movement in pixels. The max is
                             what betrays a visible lurch.

Usage:
    python test_selection.py ../data/dataset1/2FgBOgck_K0.mp4
    python test_selection.py ../data/dataset2/lRrkaLTVHrs.mp4 --mode cluster
    python test_selection.py ../data/synthetic_test.mp4 --debug-video ../output/debug.mp4
    python test_selection.py <video> --max-seconds 20 --quiet
"""

from __future__ import annotations
import argparse
import math
import os
from typing import List, Optional

import cv2

from detection import SubjectDetector
from scoring import InterestScorer
from subject_selector import SubjectSelector
from smoothing import CropTargetSmoother
from video_utils import get_video_fps, ms_to_frames
import config


DEBUG_MAX_WIDTH = 1280  # keep debug renders manageable on 4K sources


def _subject_label(result) -> str:
    c = result.primary.candidate
    return f"{c.source}/{c.class_name}/id={c.track_id}"


def draw_debug_overlay(frame, scored, result, smoothed):
    """
    Annotate a frame so the selection can be judged by eye:
      grey   -- every candidate the detector produced
      yellow -- candidates merged into the crop region (cluster mode)
      green  -- the primary subject
      blue   -- the smoothed crop target region
      red dot / green dot -- raw target centre vs smoothed centre
    """
    vis = frame.copy()

    member_ids = {id(m) for m in result.members}
    for s in scored:
        x1, y1, x2, y2 = [int(v) for v in s.candidate.bbox]
        if s is result.primary:
            continue
        colour = (0, 220, 220) if id(s) in member_ids else (130, 130, 130)
        cv2.rectangle(vis, (x1, y1), (x2, y2), colour, 1)

    px1, py1, px2, py2 = [int(v) for v in result.primary.candidate.bbox]
    cv2.rectangle(vis, (px1, py1), (px2, py2), (0, 230, 0), 2)
    cv2.putText(vis, _subject_label(result), (px1, max(14, py1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 230, 0), 1, cv2.LINE_AA)

    sx1, sy1, sx2, sy2 = [int(v) for v in smoothed.bbox]
    cv2.rectangle(vis, (sx1, sy1), (sx2, sy2), (255, 160, 0), 2)

    raw_cx, raw_cy = result.center
    cv2.circle(vis, (int(raw_cx), int(raw_cy)), 5, (0, 0, 255), -1)
    cv2.circle(vis, (int(smoothed.center_x), int(smoothed.center_y)), 7, (0, 230, 0), 2)

    banner = f"mode={result.mode} members={len(result.members)} {result.reason}"
    if smoothed.cut:
        banner = "[CUT] " + banner
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(vis, banner[:150], (8, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def run(
    video_path: str,
    max_seconds: Optional[float] = None,
    debug_video: Optional[str] = None,
    quiet: bool = False,
) -> int:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"ERROR: could not open {video_path}")
        return 1

    fps = get_video_fps(cap)
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    decision_interval_frames = ms_to_frames(config.FRAME_SAMPLE_INTERVAL_MS, fps)
    decision_dt_ms = (decision_interval_frames / fps) * 1000.0

    frame_limit = int(max_seconds * fps) if max_seconds else None

    print(f"Phase 3 selection + smoothing on {os.path.basename(video_path)}")
    print(f"  source        : {frame_w}x{frame_h} @ {fps:.2f}fps, {total_frames} frames")
    print(f"  crop mode     : {config.CROP_MODE}")
    print(f"  decisions     : every {decision_interval_frames} frames "
          f"({decision_dt_ms:.0f}ms actual, {config.FRAME_SAMPLE_INTERVAL_MS}ms configured)")
    print(f"  hysteresis    : margin {config.HYSTERESIS_SCORE_MARGIN}, "
          f"duration {config.HYSTERESIS_DURATION_MS}ms, grace {config.SUBJECT_LOST_GRACE_MS}ms")
    print(f"  smoothing     : pos tau {config.SMOOTHING_POSITION_TIME_CONSTANT_MS}ms, "
          f"size tau {config.SMOOTHING_SIZE_TIME_CONSTANT_MS}ms, "
          f"deadzone {config.SMOOTHING_DEADZONE_FRACTION}, "
          f"switch={config.SUBJECT_SWITCH_BEHAVIOR}")
    print()

    detector = SubjectDetector()
    scorer = InterestScorer(fps=fps)
    selector = SubjectSelector(frame_w, frame_h)
    smoother = CropTargetSmoother(frame_w, frame_h)

    writer = None
    debug_scale = 1.0
    if debug_video:
        os.makedirs(os.path.dirname(os.path.abspath(debug_video)), exist_ok=True)
        debug_scale = min(1.0, DEBUG_MAX_WIDTH / frame_w)
        out_size = (int(frame_w * debug_scale), int(frame_h * debug_scale))
        writer = cv2.VideoWriter(
            debug_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, out_size
        )
        if not writer.isOpened():
            print(f"WARNING: could not open debug writer for {debug_video}; continuing without it")
            writer = None

    frame_idx = 0
    decisions = 0
    # Eased steps and cut steps are tracked separately: a hard cut is a
    # deliberate jump, so folding it into the same "max step" figure as the
    # eased motion makes an intentional switch look like a smoothing failure.
    eased_steps: List[float] = []
    cut_steps: List[float] = []
    subject_labels: List[str] = []
    prev_smoothed_center = None
    last_overlay = None
    no_candidate_frames = 0
    source_counts = {}
    member_counts: List[int] = []   # cluster size per decision

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_limit and frame_idx >= frame_limit:
            break

        # Detection + tracking + scoring run EVERY frame: the tracker needs
        # consecutive frames to associate boxes, and motion/persistence are
        # frame-to-frame quantities.
        candidates = detector.detect(frame)
        scored = scorer.score_candidates(frame, candidates)

        # Crop DECISIONS are sampled -- that part is safe to do periodically.
        if frame_idx % decision_interval_frames == 0:
            result = selector.select(scored, decision_dt_ms)

            if result is None:
                no_candidate_frames += 1
                if not quiet:
                    print(f"[{frame_idx:6d}] no candidates and no held subject")
            else:
                smoothed = smoother.update(
                    result.target_bbox, decision_dt_ms, switched=result.switched
                )
                decisions += 1
                subject_labels.append(_subject_label(result))
                member_counts.append(len(result.members))
                source_counts[result.primary.candidate.source] = (
                    source_counts.get(result.primary.candidate.source, 0) + 1
                )

                if prev_smoothed_center is not None:
                    step = math.hypot(
                        smoothed.center_x - prev_smoothed_center[0],
                        smoothed.center_y - prev_smoothed_center[1],
                    )
                    (cut_steps if smoothed.cut else eased_steps).append(step)
                prev_smoothed_center = (smoothed.center_x, smoothed.center_y)

                if not quiet:
                    raw_cx, raw_cy = result.center
                    marker = "  <-- SWITCH" if result.switched else ""
                    print(
                        f"[{frame_idx:6d}] t={frame_idx / fps:6.2f}s "
                        f"subj={_subject_label(result):28s} "
                        f"score={result.primary.score:.3f} "
                        f"raw=({raw_cx:7.1f},{raw_cy:7.1f}) "
                        f"smooth=({smoothed.center_x:7.1f},{smoothed.center_y:7.1f})"
                        f"{marker}"
                    )
                    print(f"          {result.reason}")

                if writer is not None:
                    last_overlay = draw_debug_overlay(frame, scored, result, smoothed)

        # Every frame of the debug render reuses the most recent decision, which
        # is exactly what the real renderer will do between decision points.
        if writer is not None and last_overlay is not None:
            out_frame = last_overlay
            if debug_scale != 1.0:
                out_frame = cv2.resize(
                    out_frame,
                    (int(frame_w * debug_scale), int(frame_h * debug_scale)),
                    interpolation=cv2.INTER_AREA,
                )
            writer.write(out_frame)

        frame_idx += 1

    cap.release()
    if writer is not None:
        writer.release()

    # -- summary ------------------------------------------------------------
    print("\n" + "=" * 72)
    print("PHASE 3 SUMMARY")
    print("=" * 72)
    print(f"frames processed        : {frame_idx}")
    print(f"crop decisions          : {decisions}")
    if no_candidate_frames:
        print(f"decisions with nothing  : {no_candidate_frames}")
    print(f"subject switches        : {selector.switch_count}")
    if decisions:
        seconds = frame_idx / fps
        print(f"switches per minute     : {selector.switch_count / max(seconds, 1e-9) * 60:.2f}")
    print(f"hard cuts applied       : {smoother.cut_count}")
    print(f"primary source mix      : "
          f"{ {k: v for k, v in sorted(source_counts.items(), key=lambda kv: -kv[1])} }")

    distinct = len(set(subject_labels))
    print(f"distinct subject labels : {distinct}")

    if member_counts:
        merged = sum(1 for m in member_counts if m > 1)
        print(f"decisions that merged   : {merged}/{len(member_counts)} "
              f"({merged / len(member_counts) * 100:.0f}%), "
              f"mean {sum(member_counts) / len(member_counts):.2f} members, "
              f"max {max(member_counts)}")

    print(f"\nraw target travel       : {smoother.raw_path_length:10.1f} px")
    print(f"smoothed crop travel    : {smoother.smoothed_path_length:10.1f} px")
    print(f"stabilisation ratio     : {smoother.stabilisation_ratio:10.3f}  "
          f"(lower = more jitter absorbed; 1.0 = no smoothing)")

    if eased_steps:
        mean_step = sum(eased_steps) / len(eased_steps)
        max_step = max(eased_steps)
        pan_limit = config.MAX_PAN_SPEED_FRACTION_PER_SEC * frame_w * (decision_dt_ms / 1000.0)
        print(f"eased crop step         : mean {mean_step:6.2f} px, max {max_step:6.2f} px "
              f"(pan limit {pan_limit:.1f} px/decision)")
        print(f"  as % of frame width   : mean {mean_step / frame_w * 100:5.2f}%, "
              f"max {max_step / frame_w * 100:5.2f}%")
        frozen = sum(1 for s in eased_steps if s == 0.0)
        print(f"  decisions fully frozen: {frozen}/{len(eased_steps)} "
              f"({frozen / len(eased_steps) * 100:.0f}% held still by the dead zone)")
    if cut_steps:
        print(f"cut steps (intentional) : {len(cut_steps)}, "
              f"max {max(cut_steps):6.2f} px")

    if debug_video and writer is not None:
        print(f"\ndebug overlay written   : {debug_video}")

    print()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 3 subject selection + smoothing validation")
    parser.add_argument("video", nargs="?", default="../data/synthetic_test.mp4")
    parser.add_argument("--mode", choices=["dominant", "cluster"],
                        help="override config.CROP_MODE for this run")
    parser.add_argument("--max-seconds", type=float, default=None,
                        help="only process the first N seconds")
    parser.add_argument("--debug-video", default=None,
                        help="write an annotated MP4 for visual validation")
    parser.add_argument("--quiet", action="store_true",
                        help="summary metrics only, no per-decision log")
    args = parser.parse_args()

    if args.mode:
        config.CROP_MODE = args.mode

    if not os.path.exists(args.video):
        print(f"ERROR: video not found: {args.video}")
        print("\nThe dataset videos are not present in data/. Expected e.g.:")
        print("  data/dataset1/2FgBOgck_K0.mp4   (single-subject interview)")
        print("  data/dataset2/lRrkaLTVHrs.mp4   (diver + octopus, multi-subject)")
        print("\nFor a pipeline smoke test without them:")
        print("  python generate_test_video.py && python test_selection.py ../data/synthetic_test.mp4")
        return 1

    return run(args.video, args.max_seconds, args.debug_video, args.quiet)


if __name__ == "__main__":
    raise SystemExit(main())
