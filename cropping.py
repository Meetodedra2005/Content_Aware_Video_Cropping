"""
cropping.py
-----------
Phase 4: turns a crop *target* into an actual 9:16 crop *window*.

Phase 3 answers "what should we be looking at" and "where has the camera
smoothly got to". This module answers the remaining geometric question: given
that, which exact rectangle of pixels do we cut out?

Three jobs, in order of how much trouble they cause:

  1. **Size the window.** Pick 9:16 dimensions. By default this is simply the
     largest portrait window the frame allows (full height), because any
     smaller window means more upscaling at render time and a softer output.

  2. **Keep it inside the frame.** A subject walking to the edge of shot would
     otherwise pull the window off the side of the image.

  3. **Cope when the target does not fit.** A cluster region can easily be wider
     than a 9:16 window -- for a 16:9 source the window is only 31.6% of the
     frame width -- so "contain the target" is sometimes impossible and the
     window has to centre on it and crop through.

## The clamping trap

The obvious pipeline -- smooth the target, then clamp the window to the frame --
is wrong, and wrong in a way that only shows up on real footage.

When a subject stands near the left edge, the smoother keeps easing the target
leftwards past the boundary, and the clamp keeps pulling the window back. The
window sits pinned at x=0 while the two fight, and every small change in the
target produces a small unclamped movement -- visible edge jitter, exactly the
thing Phase 3 exists to prevent. The smoother's own state also drifts to a
position that is not where the camera actually is, so when the subject walks
back inwards the crop lags by however far the state drifted.

So the clamp is applied to the **target, before smoothing**
(`clamp_target_center`). The smoother then only ever chases positions the window
can legally reach, its state always matches reality, and the crop settles
against an edge instead of vibrating against it. `build_window` still applies a
final clamp, but as an assertion rather than a control mechanism -- it should
only ever bind while the smoothed *size* is still catching up to the target
size.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple

from geometry import Bbox
import config


@dataclass
class CropWindow:
    """
    A concrete rectangle to cut from the frame. Always exactly
    TARGET_ASPECT_RATIO, always fully inside the frame.
    """

    x: float          # left edge, pixels
    y: float          # top edge, pixels
    width: float
    height: float

    clamped_x: bool = False   # window was pushed back inside the left/right edge
    clamped_y: bool = False   # window was pushed back inside the top/bottom edge
    target_fits: bool = True  # False when the target region is wider/taller than the window

    @property
    def bbox(self) -> Bbox:
        return (self.x, self.y, self.x + self.width, self.y + self.height)

    @property
    def center(self) -> Tuple[float, float]:
        return (self.x + self.width / 2.0, self.y + self.height / 2.0)

    @property
    def aspect_ratio(self) -> float:
        return self.width / self.height if self.height else 0.0

    def to_int(self) -> Tuple[int, int, int, int]:
        """(x, y, w, h) rounded for pixel slicing. Width/height stay >= 1."""
        return (
            int(round(self.x)),
            int(round(self.y)),
            max(1, int(round(self.width))),
            max(1, int(round(self.height))),
        )


class CropWindowCalculator:
    """
    Stateless geometry for one video's frame size. All methods are pure --
    everything time-dependent lives in Phase 3's smoother.
    """

    def __init__(self, frame_width: int, frame_height: int):
        self.frame_width = float(frame_width)
        self.frame_height = float(frame_height)

        aspect_w, aspect_h = config.TARGET_ASPECT_RATIO
        self.aspect = aspect_w / aspect_h  # width / height, e.g. 0.5625 for 9:16

        # The largest 9:16 window this frame can supply. Normally height-limited
        # (any landscape source), but a portrait or square source is instead
        # width-limited, so both cases are handled rather than assumed.
        max_h = self.frame_height
        max_w = max_h * self.aspect
        if max_w > self.frame_width:
            max_w = self.frame_width
            max_h = max_w / self.aspect
        self.max_window_width = max_w
        self.max_window_height = max_h

    # -- sizing -------------------------------------------------------------

    def window_size(self, target_width: float, target_height: float) -> Tuple[float, float]:
        """
        Choose 9:16 window dimensions for a target region of this size.

        With zoom disabled this always returns the maximum window -- the
        best-quality choice, and the most predictable. With zoom enabled the
        window shrinks towards the padded target but never below
        CROP_MIN_HEIGHT_FRACTION of the frame height.
        """
        if not config.CROP_ZOOM_ENABLED:
            return self.max_window_width, self.max_window_height

        pad = 1.0 + 2.0 * config.CROP_PADDING_FRACTION
        needed_w = max(0.0, target_width) * pad
        needed_h = max(0.0, target_height) * pad

        # The window must satisfy BOTH dimensions. Because the aspect is fixed,
        # a too-wide target is accommodated by making the window taller.
        height_from_width = needed_w / self.aspect if self.aspect else needed_h
        window_h = max(needed_h, height_from_width)

        floor_h = config.CROP_MIN_HEIGHT_FRACTION * self.frame_height
        window_h = max(window_h, floor_h)
        window_h = min(window_h, self.max_window_height)

        return window_h * self.aspect, window_h

    # -- clamping -----------------------------------------------------------

    def clamp_target_center(
        self, center_x: float, center_y: float, window_width: float, window_height: float
    ) -> Tuple[float, float, bool, bool]:
        """
        Pull a desired window centre into the range where a window of this size
        fits entirely inside the frame.

        **Call this on the raw target, before smoothing** -- see the module
        docstring. Returns (cx, cy, clamped_x, clamped_y).
        """
        cx, clamped_x = self._clamp_axis(center_x, window_width, self.frame_width)
        cy, clamped_y = self._clamp_axis(center_y, window_height, self.frame_height)
        return cx, cy, clamped_x, clamped_y

    @staticmethod
    def _clamp_axis(center: float, window_size: float, frame_size: float) -> Tuple[float, bool]:
        half = window_size / 2.0
        if window_size > frame_size:
            # Window is genuinely larger than the frame on this axis, so no
            # placement fits: centre it and report the clamp.
            return frame_size / 2.0, True
        # Note the strict '>' above. When the window exactly equals the frame on
        # this axis -- the normal case for height with zoom disabled -- there is
        # exactly one legal position and the range check below accepts it
        # without flagging. Using '>=' here reported clamped_y on every single
        # frame of every video, which made the flag useless as the "how often
        # are we pinned to an edge" diagnostic it exists to be.
        low, high = half, frame_size - half
        if center < low:
            return low, True
        if center > high:
            return high, True
        return center, False

    def clamp_target_bbox(self, target_bbox: Bbox) -> Tuple[Bbox, bool, bool]:
        """
        Clamp a target *region* so the window built around it fits in frame,
        preserving the region's size. Returns (bbox, clamped_x, clamped_y).

        This is the form the pipeline feeds to CropTargetSmoother -- the smoother
        works in target-region terms, so the clamp has to be expressed that way
        too.

        The flags are returned rather than discarded because **this** is where
        edge clamping actually happens. The flags on the finished CropWindow
        describe only the post-smoothing safety net, which by design almost never
        fires -- reporting those alone makes a video whose subject spends half its
        time against the frame edge look like it never clamped at all.
        """
        x1, y1, x2, y2 = target_bbox
        tw, th = x2 - x1, y2 - y1
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

        win_w, win_h = self.window_size(tw, th)
        cx, cy, clamped_x, clamped_y = self.clamp_target_center(cx, cy, win_w, win_h)

        return (
            (cx - tw / 2.0, cy - th / 2.0, cx + tw / 2.0, cy + th / 2.0),
            clamped_x,
            clamped_y,
        )

    # -- construction -------------------------------------------------------

    def build_window(
        self, center_x: float, center_y: float, target_width: float, target_height: float
    ) -> CropWindow:
        """
        Build the final window around a (already smoothed) centre.

        The clamp applied here is a safety net, not the primary mechanism: the
        pipeline should have clamped the target already. It can still bind
        briefly while the smoothed window size is catching up to a shrinking
        target, which would otherwise push the window past an edge.
        """
        win_w, win_h = self.window_size(target_width, target_height)
        cx, cy, clamped_x, clamped_y = self.clamp_target_center(center_x, center_y, win_w, win_h)

        # Does the target actually fit? Reported rather than corrected -- a wide
        # cluster region genuinely cannot fit a 9:16 window (which is only 31.6%
        # of the width of a 16:9 frame), and the least-bad answer is to centre on
        # it and crop through, rather than letterbox the output.
        pad = 1.0 + 2.0 * config.CROP_PADDING_FRACTION if config.CROP_ZOOM_ENABLED else 1.0
        target_fits = (target_width * pad <= win_w + 1e-6) and (target_height * pad <= win_h + 1e-6)

        window = CropWindow(
            x=cx - win_w / 2.0,
            y=cy - win_h / 2.0,
            width=win_w,
            height=win_h,
            clamped_x=clamped_x,
            clamped_y=clamped_y,
            target_fits=target_fits,
        )

        # Kill sub-pixel overhang from the arithmetic above, so the invariant
        # "the window is inside the frame" holds exactly and slicing is safe.
        if window.x < 0:
            window.x = 0.0
        if window.y < 0:
            window.y = 0.0
        if window.x + window.width > self.frame_width:
            window.x = max(0.0, self.frame_width - window.width)
        if window.y + window.height > self.frame_height:
            window.y = max(0.0, self.frame_height - window.height)

        return window

    def window_from_smoothed(self, smoothed) -> CropWindow:
        """Build a window from a smoothing.SmoothedTarget."""
        return self.build_window(
            smoothed.center_x, smoothed.center_y, smoothed.width, smoothed.height
        )
