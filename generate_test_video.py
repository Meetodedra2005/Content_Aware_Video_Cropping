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

import cv2
import numpy as np

WIDTH, HEIGHT = 1280, 720
FPS = 30
DURATION_SEC = 5
OUTPUT_PATH = "data/synthetic_test.mp4"


def generate():
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(OUTPUT_PATH, fourcc, FPS, (WIDTH, HEIGHT))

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
