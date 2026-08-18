"""
pipeline.py
-----------
Phase 4: assembles detection -> scoring -> selection -> smoothing -> crop window
into one reusable pass over a video, yielding a crop window for **every** frame.

This is the component Phase 5 renders from, and the thing the Phase 4 harness
validates. It exists so the frame loop is written once rather than duplicated
across each test script.

## Why there is no interpolation step

The original plan had "interpolate crop coordinates between decision points" as
a distinct stage: decide the crop every 200 ms, then fill in the frames between
by interpolating from one decision to the next.

That is not needed, because running the smoother every frame does the same job
better. Crop *decisions* (which subject, what region) still happen every
FRAME_SAMPLE_INTERVAL_MS -- the two-rate design is unchanged. What changes is
that CropTargetSmoother advances one frame's worth of time on every frame,
always easing towards whichever target is currently in force. The result is a
continuous path, and:

  * **No lookahead.** Interpolating between decision N and N+1 requires knowing
    N+1, so the renderer would have to buffer a decision interval behind the
    decoder. Per-frame easing only ever needs the present.
  * **No seams.** Piecewise interpolation is only as smooth as its joins;
    velocity changes abruptly at every decision point. An EMA has no joins.
  * **It is already frame-rate correct.** alpha = 1 - exp(-dt/tau) simply gets a
    smaller dt per step, so the motion per *second* is identical whether the
    smoother is stepped 24 or 60 times a second (verified by unit test).

The cost is one exponential per frame, which is nothing next to detection.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Iterator, Optional, Tuple

import cv2
import numpy as np

from cropping import CropWindow, CropWindowCalculator
from detection import SubjectDetector
from scoring import InterestScorer, ScoredRegion
from smoothing import CropTargetSmoother, SmoothedTarget
from subject_selector import SelectionResult, SubjectSelector
from video_utils import get_video_fps, ms_to_frames
import config


@dataclass
class FrameCrop:
    """Everything the renderer (or a debug overlay) needs about one frame."""

    frame_index: int
    time_ms: float
    window: CropWindow
    smoothed: SmoothedTarget
    selection: Optional[SelectionResult]  # decision currently in force
    scored: list                          # this frame's ranked candidates
    is_decision_frame: bool
    switched: bool                        # a subject switch happened on this frame
    # Whether the TARGET had to be pulled back inside the frame before smoothing.
    # This -- not window.clamped_* -- is the real "pinned against an edge" signal.
    target_clamped_x: bool = False
    target_clamped_y: bool = False


class ReframingPipeline:
    """
    One pass over one video. Construct, then iterate `frames()`.

    Detection, tracking and scoring run every frame (tracking needs frame-to-frame
    continuity). Subject selection runs on the decision interval. Smoothing and
    crop-window construction run every frame, which is what produces a continuous
    crop path without a separate interpolation stage.
    """

    def __init__(self, video_path: str):
        self.video_path = video_path
        self._cap = cv2.VideoCapture(video_path)
        if not self._cap.isOpened():
            raise IOError(f"could not open video: {video_path}")

        self.fps = get_video_fps(self._cap)
        self.frame_width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

        self.decision_interval_frames = ms_to_frames(config.FRAME_SAMPLE_INTERVAL_MS, self.fps)
        self.decision_dt_ms = (self.decision_interval_frames / self.fps) * 1000.0
        self.frame_dt_ms = 1000.0 / self.fps

        self.detector = SubjectDetector()
        self.scorer = InterestScorer(fps=self.fps)
        self.selector = SubjectSelector(self.frame_width, self.frame_height)
        self.smoother = CropTargetSmoother(self.frame_width, self.frame_height)
        self.cropper = CropWindowCalculator(self.frame_width, self.frame_height)

        # Running counts, for validation reporting.
        self.decisions_made = 0
        self.frames_processed = 0
        self.frames_without_target = 0

    # -- iteration ----------------------------------------------------------

    def frames(self, max_frames: Optional[int] = None) -> Iterator[Tuple[np.ndarray, FrameCrop]]:
        """Yield (frame, FrameCrop) for each frame, in order."""
        current: Optional[SelectionResult] = None
        idx = 0

        while True:
            ok, frame = self._cap.read()
            if not ok:
                break
            if max_frames is not None and idx >= max_frames:
                break

            candidates = self.detector.detect(frame)
            scored: list[ScoredRegion] = self.scorer.score_candidates(frame, candidates)

            is_decision = (idx % self.decision_interval_frames == 0)
            switched = False
            if is_decision:
                result = self.selector.select(scored, self.decision_dt_ms)
                if result is not None:
                    current = result
                    switched = result.switched
                    self.decisions_made += 1

            clamp_x = clamp_y = False
            if current is None:
                # Nothing has been detected yet (a title card, a fade-in). Frame
                # the centre so output exists from frame 0 rather than starting
                # part-way through the video.
                self.frames_without_target += 1
                window = self.cropper.build_window(
                    self.frame_width / 2.0, self.frame_height / 2.0,
                    self.frame_width, self.frame_height,
                )
                smoothed = SmoothedTarget(
                    self.frame_width / 2.0, self.frame_height / 2.0,
                    window.width, window.height,
                )
            else:
                # Clamp the TARGET before smoothing, never the window after --
                # see the cropping.py module docstring for why this ordering
                # matters at frame edges.
                clamped_target, clamp_x, clamp_y = self.cropper.clamp_target_bbox(
                    current.target_bbox
                )
                smoothed = self.smoother.update(
                    clamped_target, self.frame_dt_ms, switched=switched
                )
                window = self.cropper.window_from_smoothed(smoothed)

            self.frames_processed += 1
            yield frame, FrameCrop(
                frame_index=idx,
                time_ms=idx * self.frame_dt_ms,
                window=window,
                smoothed=smoothed,
                selection=current,
                scored=scored,
                is_decision_frame=is_decision,
                switched=switched,
                target_clamped_x=clamp_x,
                target_clamped_y=clamp_y,
            )
            idx += 1

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- convenience --------------------------------------------------------

    def describe(self) -> str:
        return (
            f"{self.frame_width}x{self.frame_height} @ {self.fps:.2f}fps, "
            f"{self.total_frames} frames | decisions every "
            f"{self.decision_interval_frames} frames ({self.decision_dt_ms:.0f}ms) | "
            f"window {self.cropper.max_window_width:.0f}x"
            f"{self.cropper.max_window_height:.0f} "
            f"(zoom {'on' if config.CROP_ZOOM_ENABLED else 'off'})"
        )
