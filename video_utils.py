"""
video_utils.py
---------------
Small helpers for working with per-video timing, needed because the dataset
spans multiple frame rates (24 / 25 / 30 / 59.5 fps observed). Config values
like FRAME_SAMPLE_INTERVAL_MS and HYSTERESIS_DURATION_MS are defined in real
time, and converted to an actual frame count per-video using its own fps --
so behavior is consistent regardless of source frame rate.
"""

import cv2


def get_video_fps(cap: cv2.VideoCapture) -> float:
    """Read fps from an opened cv2.VideoCapture, with a sane fallback."""
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        return 30.0  # fallback if metadata is missing/corrupt
    return fps


def ms_to_frames(ms: float, fps: float) -> int:
    """Convert a millisecond duration to a frame count for a given fps."""
    return max(1, round((ms / 1000.0) * fps))
