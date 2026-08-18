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

    def __init__(self):
        self._prev_gray: Optional[np.ndarray] = None
        self._track_persistence: Dict[int, int] = {}   # track_id -> consecutive frames seen
        self._track_last_bbox: Dict[int, tuple] = {}    # track_id -> last seen bbox (for reuse detection)
        self._max_persistence_seen = 1                  # for normalization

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
        """Dense optical flow magnitude map between previous and current frame."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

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

        x1, y1, x2, y2 = [int(v) for v in bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(frame_w, x2), min(frame_h, y2)
        if x2 <= x1 or y2 <= y1:
            return 0.0

        region = flow_map[y1:y2, x1:x2]
        if region.size == 0:
            return 0.0

        avg_magnitude = float(np.mean(region))
        # Empirically, Farneback magnitudes for typical motion rarely exceed ~15
        # px/frame; clip and normalize rather than tracking a running max, so a
        # single fast outlier frame doesn't distort the whole scale.
        return min(1.0, avg_magnitude / 15.0)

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

            self._track_persistence[tid] = self._track_persistence.get(tid, 0) + 1
            self._track_last_bbox[tid] = cand.bbox
            self._max_persistence_seen = max(self._max_persistence_seen, self._track_persistence[tid])

        # Decay (rather than delete) persistence for tracks not seen this frame,
        # so a subject briefly occluded doesn't instantly lose its priority.
        for tid in list(self._track_persistence.keys()):
            if tid not in seen_ids:
                self._track_persistence[tid] = max(0, self._track_persistence[tid] - 2)

    def _normalized_persistence(self, track_id: Optional[int]) -> float:
        if track_id is None or track_id not in self._track_persistence:
            return 0.0
        return min(1.0, self._track_persistence[track_id] / self._max_persistence_seen)
