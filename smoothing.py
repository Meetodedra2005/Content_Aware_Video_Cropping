"""
smoothing.py
------------
Phase 3 (second half): smooths the crop target's motion over time.

SubjectSelector decides *which* region to frame and keeps that decision stable.
This module makes the *movement* of that region look like a camera operator
rather than a bounding box. Three separate problems, three separate mechanisms:

  1. Jitter -- a detector's box "breathes" by a few pixels every frame even for
     a completely stationary subject. Fixed by an exponential moving average.

  2. Drift -- an EMA never fully settles; it keeps creeping towards its target,
     so a still subject produces a slow, unmotivated pan. Fixed by a dead zone:
     movement below a threshold is ignored entirely.

  3. Whip -- a large jump in the target (subject switch, detection glitch,
     re-acquisition after occlusion) makes even a smoothed crop lurch. Fixed by
     clamping pan speed, plus an explicit cut-on-switch behaviour.

Everything is time-parameterised rather than frame-parameterised: the EMA uses
a time constant and the speed limit is per-second, so a 24fps clip and a 60fps
clip with the same decision interval produce the same camera feel. This is the
same reasoning behind FRAME_SAMPLE_INTERVAL_MS and HYSTERESIS_DURATION_MS.

Output is a smoothed *target region* (centre + size). Converting that into a
9:16 window with frame-boundary clamping is Phase 4.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple
import math

from geometry import Bbox
import config


@dataclass
class SmoothedTarget:
    """The smoothed crop target at one point in time."""

    center_x: float
    center_y: float
    width: float
    height: float
    cut: bool = False  # True when the crop was snapped rather than eased

    @property
    def bbox(self) -> Bbox:
        half_w, half_h = self.width / 2.0, self.height / 2.0
        return (
            self.center_x - half_w,
            self.center_y - half_h,
            self.center_x + half_w,
            self.center_y + half_h,
        )

    @property
    def center(self) -> Tuple[float, float]:
        return (self.center_x, self.center_y)


def ema_alpha(dt_ms: float, time_constant_ms: float) -> float:
    """
    Frame-rate-independent EMA coefficient.

        alpha = 1 - exp(-dt / tau)

    With a fixed alpha, smoothing strength would depend on how often update()
    happens -- doubling the decision rate would halve the effective smoothing.
    Deriving alpha from elapsed time means tau ("how long to converge") is the
    tunable, and it means the same thing on every video.
    """
    if time_constant_ms <= 0:
        return 1.0
    if dt_ms <= 0:
        return 0.0
    return 1.0 - math.exp(-dt_ms / time_constant_ms)


class CropTargetSmoother:
    """
    Stateful low-pass filter for the crop target.

    Call update() once per crop decision, passing the raw target region from
    SubjectSelector and the real time elapsed since the previous call.
    """

    def __init__(self, frame_width: int, frame_height: int):
        self.frame_width = frame_width
        self.frame_height = frame_height

        self._cx: Optional[float] = None
        self._cy: Optional[float] = None
        self._w: Optional[float] = None
        self._h: Optional[float] = None

        # Metrics, for numeric validation of the smoothing itself.
        self.raw_path_length = 0.0       # total distance travelled by the raw target
        self.smoothed_path_length = 0.0  # total distance travelled by the crop
        self.cut_count = 0
        self._prev_raw_center: Optional[Tuple[float, float]] = None

    def update(self, target_bbox: Bbox, dt_ms: float, switched: bool = False) -> SmoothedTarget:
        """
        Advance the smoother by dt_ms towards `target_bbox`.

        `switched` should be True on the decision where SubjectSelector changed
        subject; it selects the SUBJECT_SWITCH_BEHAVIOR path.
        """
        x1, y1, x2, y2 = target_bbox
        target_cx = (x1 + x2) / 2.0
        target_cy = (y1 + y2) / 2.0
        target_w = max(1.0, x2 - x1)
        target_h = max(1.0, y2 - y1)

        self._accumulate_raw_metric(target_cx, target_cy)

        # First call, or an intentional cut to a new subject: adopt the target
        # exactly. Easing across the frame to a newly chosen subject looks like
        # the tracker lost its lock; a hard cut reads as an editorial decision.
        cut = self._cx is None or (switched and config.SUBJECT_SWITCH_BEHAVIOR == "cut")
        if cut:
            if self._cx is not None:
                self.cut_count += 1
            self._cx, self._cy = target_cx, target_cy
            self._w, self._h = target_w, target_h
            return SmoothedTarget(self._cx, self._cy, self._w, self._h, cut=True)

        prev_cx, prev_cy = self._cx, self._cy

        # --- 1. Dead zone -------------------------------------------------
        # Inside the dead zone the target counts as "not actually moving", so
        # the crop holds position instead of creeping after detector noise.
        dead_x = config.SMOOTHING_DEADZONE_FRACTION * self.frame_width
        dead_y = config.SMOOTHING_DEADZONE_FRACTION * self.frame_height
        effective_cx = self._cx if abs(target_cx - self._cx) < dead_x else target_cx
        effective_cy = self._cy if abs(target_cy - self._cy) < dead_y else target_cy

        # --- 2. Exponential moving average --------------------------------
        pos_alpha = ema_alpha(dt_ms, config.SMOOTHING_POSITION_TIME_CONSTANT_MS)
        size_alpha = ema_alpha(dt_ms, config.SMOOTHING_SIZE_TIME_CONSTANT_MS)

        new_cx = self._cx + pos_alpha * (effective_cx - self._cx)
        new_cy = self._cy + pos_alpha * (effective_cy - self._cy)
        self._w = self._w + size_alpha * (target_w - self._w)
        self._h = self._h + size_alpha * (target_h - self._h)

        # --- 3. Pan speed limit -------------------------------------------
        # Backstop for the case the EMA cannot handle: a target that jumps a
        # long way in one step (re-acquisition, a bad detection) would still
        # produce a visible lurch, because alpha * huge_delta is itself huge.
        max_step = (
            config.MAX_PAN_SPEED_FRACTION_PER_SEC * self.frame_width * (dt_ms / 1000.0)
        )
        if max_step > 0:
            dx, dy = new_cx - prev_cx, new_cy - prev_cy
            dist = math.hypot(dx, dy)
            if dist > max_step:
                ratio = max_step / dist
                new_cx = prev_cx + dx * ratio
                new_cy = prev_cy + dy * ratio

        self._cx, self._cy = new_cx, new_cy
        self.smoothed_path_length += math.hypot(new_cx - prev_cx, new_cy - prev_cy)

        return SmoothedTarget(self._cx, self._cy, self._w, self._h, cut=False)

    def _accumulate_raw_metric(self, target_cx: float, target_cy: float) -> None:
        if self._prev_raw_center is not None:
            px, py = self._prev_raw_center
            self.raw_path_length += math.hypot(target_cx - px, target_cy - py)
        self._prev_raw_center = (target_cx, target_cy)

    # -- metrics ------------------------------------------------------------

    @property
    def stabilisation_ratio(self) -> float:
        """
        smoothed_path_length / raw_path_length.

        The headline number for validating smoothing: how much of the raw
        target's total travel survived filtering. 1.0 means no smoothing at all;
        lower means the crop moved less than the noisy target did. Cuts are
        excluded from smoothed_path_length by design -- a deliberate cut is not
        jitter, and counting it would make an intentional switch look like
        instability.
        """
        if self.raw_path_length <= 0:
            return 0.0
        return self.smoothed_path_length / self.raw_path_length

    @property
    def current(self) -> Optional[SmoothedTarget]:
        if self._cx is None:
            return None
        return SmoothedTarget(self._cx, self._cy, self._w, self._h)
