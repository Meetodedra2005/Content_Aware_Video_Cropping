"""
generate_test_video.py
-----------------------
Creates small synthetic landscape videos for validating pipeline *behaviour*
that real footage happens not to contain.

These do NOT test detection accuracy -- YOLO will not recognise drawn circles as
real objects, so they mostly exercise the motion-saliency fallback path. Their
value is control: you can put a subject exactly where you need it.

Scenarios:

    default  Two subjects -- one crossing fast, one hovering near centre.
             A general smoke test for detection, tracking and scoring.

    edges    One subject that travels hard into the left and right frame edges
             and back. Phase 4's crop window has to clamp against the frame
             boundary here, which is a code path none of the 21 dataset videos
             reach -- their subjects all stay comfortably mid-frame, so every
             real video reports 0% clamping. Without this clip, edge behaviour
             is only ever covered by unit tests.

Usage:
    python generate_test_video.py                 # default scenario
    python generate_test_video.py --scenario edges
"""

import argparse
import math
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
_DATA_DIR = os.path.join(_PROJECT_ROOT, "data")

OUTPUT_PATHS = {
    "default": os.path.join(_DATA_DIR, "synthetic_test.mp4"),
    "edges": os.path.join(_DATA_DIR, "synthetic_edges.mp4"),
}


def _open_writer(path: str) -> cv2.VideoWriter:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise RuntimeError(f"could not open VideoWriter for {path}")
    return writer


def generate_default(n_frames: int, writer: cv2.VideoWriter) -> None:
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


def generate_edges(n_frames: int, writer: cv2.VideoWriter) -> None:
    """
    A single subject sweeping between the extreme left and right of frame.

    The sweep is a cosine rather than a linear ramp so the subject decelerates
    into each edge and dwells there for several frames -- a linear pass would
    touch the boundary for a single frame and never show whether the crop
    *settles* against the edge or vibrates against it.
    """
    radius = 55
    for i in range(n_frames):
        frame = np.full((HEIGHT, WIDTH, 3), (35, 35, 35), dtype=np.uint8)

        # Two full sweeps across the clip: 0 -> right edge -> left edge -> ...
        phase = (i / n_frames) * 2.0 * math.pi * 2.0
        t = (1.0 - math.cos(phase)) / 2.0          # 0..1, slow at both ends
        x = int(radius + t * (WIDTH - 2 * radius))  # reaches within `radius` of each edge
        y = HEIGHT // 2 + int(40 * math.sin(phase * 0.5))

        cv2.circle(frame, (x, y), radius, (60, 200, 255), -1)
        # A little internal structure so frame differencing produces a solid,
        # stable blob rather than only reacting to the leading/trailing arc.
        cv2.circle(frame, (x, y), radius // 2, (30, 120, 200), -1)

        writer.write(frame)


def generate(scenario: str = "default") -> str:
    path = OUTPUT_PATHS[scenario]
    writer = _open_writer(path)
    n_frames = FPS * DURATION_SEC
    try:
        if scenario == "edges":
            generate_edges(n_frames, writer)
        else:
            generate_default(n_frames, writer)
    finally:
        writer.release()
    print(f"Synthetic '{scenario}' video written to {path} "
          f"({n_frames} frames, {WIDTH}x{HEIGHT}, {FPS}fps)")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a synthetic test clip")
    parser.add_argument("--scenario", choices=sorted(OUTPUT_PATHS), default="default")
    args = parser.parse_args()
    generate(args.scenario)
