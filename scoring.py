"""
scoring.py
----------
Computes an "interest score" for each candidate region detected in a frame,
so we can rank subjects and decide which one(s) the crop should follow.

    interest_score = w_conf    * confidence
                    + w_size    * relative_size
                    + w_center  * centrality
                    + w_motion  * motion_magnitude
                    + w_persist * track_persistence

All components are normalized to [0, 1] before weighting (see config.py for
the weights themselves), so the formula stays meaningful across very
different content types -- a fast-moving car and a static podcast speaker
are scored on the same scale.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Optional
import cv2
import numpy as np

from detection import CandidateRegion
from geometry import relative_size, centrality, normalized_center_distance
import config


@dataclass
class ScoredRegion:
    """A candidate region paired with its computed interest score and score breakdown."""
    candidate: CandidateRegion
    score: float
    breakdown: Dict[str, float]  # individual component values, useful for debugging/writeup


class InterestScorer:
    """
    Stateful scorer: tracks per-track_id persistence across frames and
    computes optical-flow-based motion magnitude between consecutive frames.
    """

    def __init__(self, fps: float = 30.0):
        self._fps = fps if fps and fps > 0 else 30.0
        self._prev_gray: Optional[np.ndarray] = None
        self._track_persistence: Dict[int, int] = {}   # track_id -> consecutive frames seen
        self._track_last_bbox: Dict[int, tuple] = {}    # track_id -> last seen bbox (for reuse detection)
        # Frames of continuous tracking after which persistence saturates at 1.0.
        # Derived from a millisecond config value so behaviour matches across the
        # dataset's mixed frame rates.
        self._persistence_saturation_frames = max(
            1, round((config.PERSISTENCE_SATURATION_MS / 1000.0) * fps)
        )

    def score_candidates(
        self,
        frame: np.ndarray,
        candidates: List[CandidateRegion],
    ) -> List[ScoredRegion]:
        """Score every candidate region detected in the current frame."""
        h, w = frame.shape[:2]
        flow_magnitude_map = self._compute_optical_flow_magnitude(frame)

        self._update_track_persistence(candidates, w, h)

        scored: List[ScoredRegion] = []
        for cand in candidates:
            rel_size = relative_size(cand.bbox, w, h)
            center_score = centrality(cand.bbox, w, h)
            motion_score = self._region_motion_magnitude(flow_magnitude_map, cand.bbox, w, h)
            persistence_score = self._normalized_persistence(cand.track_id)

            weights = config.SCORE_WEIGHTS
            total = (
                weights["confidence"] * cand.confidence
                + weights["relative_size"] * rel_size
                + weights["centrality"] * center_score
                + weights["motion_magnitude"] * motion_score
                + weights["track_persistence"] * persistence_score
            )

            scored.append(
                ScoredRegion(
                    candidate=cand,
                    score=total,
                    breakdown={
                        "confidence": cand.confidence,
                        "relative_size": rel_size,
                        "centrality": center_score,
                        "motion_magnitude": motion_score,
                        "track_persistence": persistence_score,
                    },
                )
            )

        scored.sort(key=lambda s: s.score, reverse=True)
        return scored

    # -- internal helpers ---------------------------------------------------

    def _compute_optical_flow_magnitude(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Dense optical flow magnitude map between previous and current frame.

        Computed on a downscaled copy (FLOW_MAX_WIDTH): Farneback cost scales
        with pixel count, and we only ever read a region *average* out of this
        map, so full resolution buys nothing. Bboxes are mapped into this
        resolution when sampling, using the flow map's own dimensions.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        h, w = gray.shape[:2]
        if w > config.FLOW_MAX_WIDTH:
            flow_scale = config.FLOW_MAX_WIDTH / w
            gray = cv2.resize(
                gray,
                (config.FLOW_MAX_WIDTH, max(1, int(h * flow_scale))),
                interpolation=cv2.INTER_AREA,
            )

        if self._prev_gray is None:
            self._prev_gray = gray
            return None

        flow = cv2.calcOpticalFlowFarneback(
            self._prev_gray, gray, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
        )
        self._prev_gray = gray

        magnitude, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        return magnitude

    def _region_motion_magnitude(
        self,
        flow_map: Optional[np.ndarray],
        bbox,
        frame_w: int,
        frame_h: int,
    ) -> float:
        """Average optical-flow magnitude within a bbox, normalized to [0, 1]."""
        if flow_map is None:
            return 0.0

        # Map the full-resolution bbox into flow-map coordinates.
        map_h, map_w = flow_map.shape[:2]
        sx = map_w / float(frame_w) if frame_w else 1.0
        sy = map_h / float(frame_h) if frame_h else 1.0

        x1, y1, x2, y2 = bbox
        x1, x2 = int(x1 * sx), int(x2 * sx)
        y1, y2 = int(y1 * sy), int(y2 * sy)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(map_w, x2), min(map_h, y2)
        # A subject can be smaller than one flow-map pixel after downscaling;
        # widen to a minimum 1px window rather than reporting zero motion.
        if x2 <= x1:
            x2 = min(map_w, x1 + 1)
        if y2 <= y1:
            y2 = min(map_h, y1 + 1)
        if x2 <= x1 or y2 <= y1:
            return 0.0

        region = flow_map[y1:y2, x1:x2]
        if region.size == 0:
            return 0.0

        avg_magnitude = float(np.mean(region))

        # Convert "pixels per frame in flow-map space" into the resolution- and
        # fps-independent unit "fraction of frame width per second", then clip
        # against the saturation point. Clipping (rather than tracking a running
        # max) keeps one fast outlier frame from rescaling the whole video.
        fraction_per_frame = avg_magnitude / float(map_w)
        fraction_per_sec = fraction_per_frame * self._fps
        return min(1.0, fraction_per_sec / config.MOTION_SATURATION_FRACTION_PER_SEC)

    def _update_track_persistence(self, candidates: List[CandidateRegion], frame_w: int, frame_h: int) -> None:
        """
        Increment persistence counters for tracks seen this frame, decay others.

        Guards against ByteTrack ID reuse: if a track_id's bbox has jumped
        further than TRACK_ID_REUSE_DISTANCE_THRESHOLD since its last sighting,
        it's very likely a recycled ID assigned to a new, unrelated subject --
        so we reset persistence instead of crediting it with prior history.
        """
        seen_ids = {c.track_id for c in candidates if c.track_id is not None}

        for cand in candidates:
            tid = cand.track_id
            if tid is None:
                continue

            if tid in self._track_last_bbox:
                dist = normalized_center_distance(self._track_last_bbox[tid], cand.bbox, frame_w, frame_h)
                if dist > config.TRACK_ID_REUSE_DISTANCE_THRESHOLD:
                    # Treat as a different physical subject reusing an old ID.
                    self._track_persistence[tid] = 0

            self._track_persistence[tid] = min(
                self._persistence_saturation_frames,
                self._track_persistence.get(tid, 0) + 1,
            )
            self._track_last_bbox[tid] = cand.bbox

        # Decay (rather than delete) persistence for tracks not seen this frame,
        # so a subject briefly occluded doesn't instantly lose its priority.
        for tid in list(self._track_persistence.keys()):
            if tid not in seen_ids:
                self._track_persistence[tid] = max(0, self._track_persistence[tid] - 2)

    def _normalized_persistence(self, track_id: Optional[int]) -> float:
        """
        Persistence as a [0, 1] fraction of PERSISTENCE_SATURATION_MS worth of
        continuous tracking. Normalizing against this fixed cap (rather than the
        longest-lived track seen so far) keeps the component bounded: a subject
        tracked for the whole video saturates at 1.0 instead of inflating the
        denominator and flattening every other candidate's persistence to ~0.
        """
        if track_id is None or track_id not in self._track_persistence:
            return 0.0
        return min(1.0, self._track_persistence[track_id] / self._persistence_saturation_frames)
