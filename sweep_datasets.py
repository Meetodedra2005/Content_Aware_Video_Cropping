"""
sweep_datasets.py
-----------------
Broad robustness check across both datasets.

test_selection.py validates one video in depth. This runs a short slice of
*many* videos to answer a different question: does the pipeline hold up across
the full spread of content -- 720p to 4K, 24 to 60fps, talking heads to drone
shots to underwater footage -- without crashing, stalling, or degenerating into
constant subject switching.

Per video it reports the Phase 3 health indicators side by side, so an outlier
is obvious at a glance:

    switches/min  -- should be low; a spike means hysteresis is mistuned for
                     that content type
    stab ratio    -- smoothed travel / raw travel; near 1.0 means smoothing is
                     not engaging
    frozen %      -- decisions held completely still by the dead zone
    merged %      -- decisions where cluster mode combined subjects

Usage:
    python sweep_datasets.py                       # both datasets, dominant
    python sweep_datasets.py --mode cluster
    python sweep_datasets.py --seconds 12 --dataset 2
"""

from __future__ import annotations
import argparse
import glob
import math
import os
import sys
import traceback
from typing import Optional

import cv2

from detection import SubjectDetector
from scoring import InterestScorer
from subject_selector import SubjectSelector
from smoothing import CropTargetSmoother
from video_utils import get_video_fps, ms_to_frames
import config


# A full sweep takes tens of minutes. With Python's default block buffering on a
# redirected stdout, nothing appears until the process exits -- making a long run
# indistinguishable from a hung one. Line buffering keeps progress visible when
# the output is piped to a file.
sys.stdout.reconfigure(line_buffering=True)


def analyse(video_path: str, seconds: float) -> Optional[dict]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    fps = get_video_fps(cap)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = ms_to_frames(config.FRAME_SAMPLE_INTERVAL_MS, fps)
    dt = step / fps * 1000.0

    detector = SubjectDetector()
    scorer = InterestScorer(fps=fps)
    selector = SubjectSelector(w, h)
    smoother = CropTargetSmoother(w, h)

    limit = int(seconds * fps)
    idx = decisions = frozen = merged = empty = 0
    eased = []
    prev_center = None
    sources = {}

    while idx < limit:
        ok, frame = cap.read()
        if not ok:
            break
        scored = scorer.score_candidates(frame, detector.detect(frame))

        if idx % step == 0:
            result = selector.select(scored, dt)
            if result is None:
                empty += 1
            else:
                sm = smoother.update(result.target_bbox, dt, switched=result.switched)
                decisions += 1
                if len(result.members) > 1:
                    merged += 1
                sources[result.primary.candidate.source] = (
                    sources.get(result.primary.candidate.source, 0) + 1
                )
                if prev_center is not None and not sm.cut:
                    d = math.hypot(sm.center_x - prev_center[0], sm.center_y - prev_center[1])
                    eased.append(d)
                    if d == 0.0:
                        frozen += 1
                prev_center = (sm.center_x, sm.center_y)
        idx += 1

    cap.release()
    elapsed = idx / fps if fps else 0.0
    return {
        "name": os.path.basename(video_path),
        "res": f"{w}x{h}",
        "fps": fps,
        "decisions": decisions,
        "empty": empty,
        "switches": selector.switch_count,
        "switches_per_min": selector.switch_count / max(elapsed, 1e-9) * 60,
        "stab": smoother.stabilisation_ratio,
        "frozen_pct": (frozen / len(eased) * 100) if eased else 0.0,
        "merged_pct": (merged / decisions * 100) if decisions else 0.0,
        "mean_step_pct": (sum(eased) / len(eased) / w * 100) if eased else 0.0,
        "top_source": max(sources, key=sources.get) if sources else "-",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Robustness sweep across the datasets")
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--mode", choices=["dominant", "cluster"], default=None)
    parser.add_argument("--dataset", choices=["1", "2", "both"], default="both")
    args = parser.parse_args()

    if args.mode:
        config.CROP_MODE = args.mode

    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    folders = []
    if args.dataset in ("1", "both"):
        folders.append(("Dataset1", os.path.join(root, "Dataset1")))
    if args.dataset in ("2", "both"):
        folders.append(("Dataset2", os.path.join(root, "Dataset2")))

    print(f"Robustness sweep -- first {args.seconds:.0f}s of each video, "
          f"CROP_MODE={config.CROP_MODE}\n")
    header = (f"{'video':24s} {'resolution':>11s} {'fps':>6s} {'dec':>4s} "
              f"{'sw/min':>7s} {'stab':>6s} {'frozen':>7s} {'merged':>7s} "
              f"{'step%':>6s} {'source':>7s}")
    failures = []

    for label, folder in folders:
        videos = sorted(glob.glob(os.path.join(folder, "*.mp4")))
        if not videos:
            print(f"{label}: no videos found in {folder}\n")
            continue
        print(f"--- {label} ({len(videos)} videos) ---")
        print(header)
        for path in videos:
            try:
                r = analyse(path, args.seconds)
            except Exception:
                failures.append((os.path.basename(path), traceback.format_exc()))
                print(f"{os.path.basename(path):24s}   *** ERROR (see end of report) ***")
                continue
            if r is None:
                failures.append((os.path.basename(path), "could not open video"))
                print(f"{os.path.basename(path):24s}   *** could not open ***")
                continue
            print(f"{r['name']:24s} {r['res']:>11s} {r['fps']:6.2f} {r['decisions']:4d} "
                  f"{r['switches_per_min']:7.1f} {r['stab']:6.3f} {r['frozen_pct']:6.0f}% "
                  f"{r['merged_pct']:6.0f}% {r['mean_step_pct']:5.2f}% {r['top_source']:>7s}")
        print()

    if failures:
        print("=" * 72)
        print(f"{len(failures)} FAILURE(S)")
        print("=" * 72)
        for name, tb in failures:
            print(f"\n--- {name} ---\n{tb}")
        return 1

    print("All videos processed without error.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
