"""
test_pipeline.py
-----------------
Quick end-to-end smoke test: reads a video, samples frames, runs detection
+ scoring, and prints the top-ranked candidate region per sampled frame.

Usage:
    python src/test_pipeline.py data/synthetic_test.mp4
"""

import sys
import cv2

from detection import SubjectDetector
from scoring import InterestScorer
from video_utils import get_video_fps, ms_to_frames
import config


def run(video_path: str, max_samples: int = 15):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"ERROR: could not open {video_path}")
        return

    detector = SubjectDetector()
    scorer = InterestScorer()

    fps = get_video_fps(cap)
    sample_interval_frames = ms_to_frames(config.FRAME_SAMPLE_INTERVAL_MS, fps)

    frame_idx = 0
    samples_processed = 0

    print(f"Running pipeline on {video_path} (fps={fps:.1f})")
    print(f"(detection+tracking runs every frame; decisions/logging every "
          f"{sample_interval_frames} frames = {config.FRAME_SAMPLE_INTERVAL_MS}ms)\n")

    while samples_processed < max_samples:
        ret, frame = cap.read()
        if not ret:
            break

        # Detection/tracking MUST run every frame -- tracking needs continuity.
        candidates = detector.detect(frame)
        scored = scorer.score_candidates(frame, candidates)

        if frame_idx % sample_interval_frames == 0:
            print(f"--- Frame {frame_idx} ---")
            if not scored:
                print("  No candidates detected.")
            else:
                top = scored[0]
                print(
                    f"  Top candidate: source={top.candidate.source} "
                    f"class={top.candidate.class_name} track_id={top.candidate.track_id} "
                    f"bbox={tuple(round(v, 1) for v in top.candidate.bbox)} "
                    f"score={top.score:.3f}"
                )
                print(f"  Breakdown: { {k: round(v, 3) for k, v in top.breakdown.items()} }")
                print(f"  Total candidates this frame: {len(scored)}")

            samples_processed += 1

        frame_idx += 1

    cap.release()
    print(f"\nDone. Processed {samples_processed} sampled frames out of {frame_idx} total frames read.")


if __name__ == "__main__":
    video_path = sys.argv[1] if len(sys.argv) > 1 else "data/synthetic_test.mp4"
    run(video_path)
