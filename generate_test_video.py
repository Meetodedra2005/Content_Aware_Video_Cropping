"""
generate_test_video.py
-----------------------
Creates a small synthetic landscape video with moving shapes, purely to
validate that the pipeline runs end-to-end (frame reading, detection,
motion fallback, scoring) before real dataset footage is available.

This does NOT test detection accuracy -- YOLO won't recognize drawn circles
as real objects, so this specifically exercises the motion-saliency fallback
path alongside the rest of the pipeline.
"""

import os
import cv2
import numpy as np

WIDTH, HEIGHT = 1280, 720
FPS = 30
DURATION_SEC = 5

# Resolved relative to this file, not the working directory: the documented way
# to run the harnesses is from inside src/, where a bare "data/..." path points
# at a non-existent src/data/ and cv2.VideoWriter fails *silently* (it returns
# an unopened writer rather than raising).
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_PATH = os.path.join(_PROJECT_ROOT, "data", "synthetic_test.mp4")


def generate():
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(OUTPUT_PATH, fourcc, FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise RuntimeError(f"could not open VideoWriter for {OUTPUT_PATH}")

    n_frames = FPS * DURATION_SEC
    for i in range(n_frames):
        frame = np.full((HEIGHT, WIDTH, 3), (40, 40, 40), dtype=np.uint8)  # dark background

        # "Subject A": a circle moving fast across the frame (simulates a car/action subject)
        ax = int((i / n_frames) * WIDTH)
        ay = HEIGHT // 3
        cv2.circle(frame, (ax, ay), 40, (0, 140, 255), -1)

        # "Subject B": a slower circle near the center (simulates a talking-head subject)
        bx = WIDTH // 2 + int(30 * np.sin(i / 10))
        by = HEIGHT // 2
        cv2.circle(frame, (bx, by), 60, (255, 100, 100), -1)

        writer.write(frame)

    writer.release()
    print(f"Synthetic test video written to {OUTPUT_PATH} ({n_frames} frames, {WIDTH}x{HEIGHT})")


if __name__ == "__main__":
    generate()
