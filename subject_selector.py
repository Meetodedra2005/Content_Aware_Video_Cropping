"""
subject_selector.py
-------------------
Phase 3: turns a per-frame *ranked* list of candidate regions (from
scoring.InterestScorer) into a single, temporally *stable* crop target.

Scoring alone is not enough. On real footage the top-ranked candidate changes
constantly -- two subjects sat 0.03 apart in score on dataset1's interview
clip, a detector drops a box for one frame, a motion blob briefly outscores a
person. Cropping to whatever ranks first at each instant produces a crop that
flickers between subjects, which looks broken regardless of how good the
underlying detection is.

This module adds the missing temporal layer:

  * subject re-identification -- decide whether the current top candidate is
    the subject we are already following, without trusting track_id blindly
    (ByteTrack recycles IDs, and motion blobs have none)
  * hysteresis -- a challenger must beat the incumbent by a score margin AND
    sustain that lead for a duration before the crop switches subjects
  * a lost-subject grace period -- a momentarily undetected subject is held,
    not abandoned
  * cluster mode -- when the interesting event involves several nearby
    subjects (child + dog, divers in a group), frame the group as one region

The output is a target *region* in full-resolution frame coordinates. Turning
that region into an actual 9:16 crop window is Phase 4's job; smoothing the
region's movement over time is smoothing.CropTargetSmoother.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional
import math

from scoring import ScoredRegion
from geometry import (
    Bbox,
    bbox_area,
    bbox_center,
    iou,
    normalized_center_distance,
    union_bbox,
)
import config


@dataclass
class SelectionResult:
    """The crop target decided at one decision point."""

    target_bbox: Bbox               # region to frame: primary alone, or cluster union
    primary: ScoredRegion           # the subject being followed
    members: List[ScoredRegion]     # everything merged into target_bbox (primary first)
    mode: str                       # "dominant" | "cluster"
    switched: bool                  # True if the followed subject changed at this decision
    reason: str                     # human-readable explanation, for logs/validation

    @property
    def center(self):
        return bbox_center(self.target_bbox)


@dataclass
class _PrimaryState:
    """What we remember about the subject currently being followed."""

    track_id: Optional[int]
    bbox: Bbox
    score: float
    source: str
    class_name: Optional[str]
    lost_for_ms: float = 0.0


@dataclass
class _Challenger:
    """A candidate that is currently out-scoring the incumbent, and for how long."""

    track_id: Optional[int]
    bbox: Bbox
    leading_for_ms: float = 0.0


class SubjectSelector:
    """
    Stateful across decision points -- the whole purpose of this class is the
    state it carries between calls.

    Call select() once per *crop decision* (every FRAME_SAMPLE_INTERVAL_MS),
    not once per frame. Detection and scoring still run every frame upstream
    because tracking needs frame-to-frame continuity; crop decisions do not.
    """

    def __init__(self, frame_width: int, frame_height: int):
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.cluster_distance_threshold = self._cluster_distance_threshold(
            frame_width, frame_height
        )
        self._primary: Optional[_PrimaryState] = None
        self._challenger: Optional[_Challenger] = None
        self._last_result: Optional[SelectionResult] = None
        self.switch_count = 0  # exposed for validation/metrics

    @staticmethod
    def _cluster_distance_threshold(frame_width: int, frame_height: int) -> float:
        """
        Per-video merge distance, in the same frame-diagonal units that
        geometry.normalized_center_distance returns.

        Config states the criterion as a fraction of the portrait crop's width
        (see CLUSTER_DISTANCE_FRACTION_OF_CROP); this converts it for the actual
        frame shape. Doing the conversion per video is what keeps clustering
        correct on non-16:9 sources -- the dataset's 2.35:1 ultrawide clips have
        a portrait crop that is a visibly smaller share of their diagonal than a
        16:9 clip's, so one fixed diagonal-relative constant cannot serve both.
        """
        aspect_w, aspect_h = config.TARGET_ASPECT_RATIO
        portrait_crop_width = frame_height * (aspect_w / aspect_h)
        diagonal = math.hypot(frame_width, frame_height)
        if diagonal <= 0:
            return 0.0
        return config.CLUSTER_DISTANCE_FRACTION_OF_CROP * portrait_crop_width / diagonal

    # -- public API ---------------------------------------------------------

    def select(self, scored: List[ScoredRegion], dt_ms: float) -> Optional[SelectionResult]:
        """
        Decide the crop target for this decision point.

        `scored` is the ranked output of InterestScorer for the current frame
        (highest score first). `dt_ms` is the real time elapsed since the
        previous decision -- hysteresis and the grace period are measured in
        time, not in decision counts, so they behave the same on a 24fps clip
        and a 59.94fps clip.

        Returns None only when there is nothing to follow at all (no candidates
        and no held subject); the caller should then keep its previous crop.
        """
        if not scored:
            return self._handle_no_candidates(dt_ms)

        top = scored[0]

        # Bootstrap: nothing being followed yet, adopt the best candidate.
        if self._primary is None:
            self._adopt(top)
            return self._build_result(
                top, scored, switched=True, reason="bootstrap: first subject acquired"
            )

        incumbent = self._match_primary(scored)

        if incumbent is None:
            return self._handle_lost_primary(top, scored, dt_ms)

        # Incumbent is visible again -> clear any accumulated grace time.
        self._primary.lost_for_ms = 0.0
        self._refresh(incumbent)

        # The incumbent still ranks first: nothing to decide.
        if incumbent is top:
            self._challenger = None
            return self._build_result(
                incumbent, scored, switched=False,
                reason=f"holding subject (still top, score={incumbent.score:.3f})",
            )

        # Someone else ranks first -- does hysteresis allow a switch?
        lead = top.score - incumbent.score
        if lead < config.HYSTERESIS_SCORE_MARGIN:
            self._challenger = None
            return self._build_result(
                incumbent, scored, switched=False,
                reason=(
                    f"holding subject (challenger leads by only {lead:.3f} "
                    f"< margin {config.HYSTERESIS_SCORE_MARGIN})"
                ),
            )

        # Lead is big enough -- must it also be sustained?
        if self._challenger is not None and self._same_subject(
            self._challenger.track_id, self._challenger.bbox, top
        ):
            self._challenger.leading_for_ms += dt_ms
            self._challenger.track_id = top.candidate.track_id
            self._challenger.bbox = top.candidate.bbox
        else:
            # New challenger -- start its clock. dt_ms counts from this decision,
            # so a lead first observed now is credited with this interval.
            self._challenger = _Challenger(
                track_id=top.candidate.track_id,
                bbox=top.candidate.bbox,
                leading_for_ms=dt_ms,
            )

        if self._challenger.leading_for_ms >= config.HYSTERESIS_DURATION_MS:
            self._adopt(top)
            self._challenger = None
            self.switch_count += 1
            return self._build_result(
                top, scored, switched=True,
                reason=(
                    f"SWITCH: challenger sustained a {lead:.3f} lead for "
                    f">= {config.HYSTERESIS_DURATION_MS}ms"
                ),
            )

        return self._build_result(
            incumbent, scored, switched=False,
            reason=(
                f"holding subject (challenger leads by {lead:.3f} but only for "
                f"{self._challenger.leading_for_ms:.0f}ms / {config.HYSTERESIS_DURATION_MS}ms)"
            ),
        )

    # -- subject continuity -------------------------------------------------

    def _match_primary(self, scored: List[ScoredRegion]) -> Optional[ScoredRegion]:
        """
        Find the candidate in this frame that is the same physical subject as
        the one we are following, or None if it is not present.

        Deliberately does not trust track_id on its own -- see SUBJECT_MATCH_*
        in config.py for why.
        """
        assert self._primary is not None
        return self._find_match(self._primary.track_id, self._primary.bbox, scored)

    def _find_match(
        self, track_id: Optional[int], bbox: Bbox, scored: List[ScoredRegion]
    ) -> Optional[ScoredRegion]:
        w, h = self.frame_width, self.frame_height

        # 1. Same track_id, and it has not teleported (guards against ID reuse:
        #    ByteTrack gave the diver's face and the octopus the same id=5 on
        #    dataset2, so an ID match with no spatial check is not evidence).
        if track_id is not None:
            for s in scored:
                if s.candidate.track_id == track_id:
                    dist = normalized_center_distance(bbox, s.candidate.bbox, w, h)
                    if dist <= config.SUBJECT_MATCH_DISTANCE_THRESHOLD:
                        return s
                    break  # ID present but somewhere else entirely -> recycled ID

        # 2. Strongest spatial overlap. Covers ID changes after occlusion, and
        #    motion-fallback blobs which carry no ID at all.
        best, best_iou = None, 0.0
        for s in scored:
            overlap = iou(bbox, s.candidate.bbox)
            if overlap > best_iou:
                best, best_iou = s, overlap
        if best is not None and best_iou >= config.SUBJECT_MATCH_IOU_THRESHOLD:
            return best

        # 3. Nearest centre. A fast subject (drone shot, stunt car) can move far
        #    enough between decisions that its boxes no longer overlap at all.
        nearest, nearest_dist = None, float("inf")
        for s in scored:
            dist = normalized_center_distance(bbox, s.candidate.bbox, w, h)
            if dist < nearest_dist:
                nearest, nearest_dist = s, dist
        if nearest is not None and nearest_dist <= config.SUBJECT_MATCH_DISTANCE_THRESHOLD:
            return nearest

        return None

    def _same_subject(self, track_id: Optional[int], bbox: Bbox, region: ScoredRegion) -> bool:
        """Is `region` the same subject as the (track_id, bbox) pair? Used for challenger continuity."""
        return self._find_match(track_id, bbox, [region]) is not None

    # -- state transitions --------------------------------------------------

    def _adopt(self, region: ScoredRegion) -> None:
        """Start following `region` as the primary subject."""
        c = region.candidate
        self._primary = _PrimaryState(
            track_id=c.track_id,
            bbox=c.bbox,
            score=region.score,
            source=c.source,
            class_name=c.class_name,
        )

    def _refresh(self, region: ScoredRegion) -> None:
        """Update the followed subject's position/score, keeping its identity."""
        assert self._primary is not None
        c = region.candidate
        # Adopt the current track_id: a subject that reappears after occlusion
        # is often re-issued a new ID, and we want to follow it by the new one.
        self._primary.track_id = c.track_id
        self._primary.bbox = c.bbox
        self._primary.score = region.score
        self._primary.source = c.source
        self._primary.class_name = c.class_name

    def _handle_lost_primary(
        self, top: ScoredRegion, scored: List[ScoredRegion], dt_ms: float
    ) -> SelectionResult:
        """
        The subject we were following is not among this frame's candidates.

        Hold the last known target for SUBJECT_LOST_GRACE_MS before adopting a
        replacement, so a single dropped detection does not cause a switch.
        """
        assert self._primary is not None
        self._primary.lost_for_ms += dt_ms

        if self._primary.lost_for_ms < config.SUBJECT_LOST_GRACE_MS:
            reason = (
                f"subject not detected, holding last target "
                f"({self._primary.lost_for_ms:.0f}ms / {config.SUBJECT_LOST_GRACE_MS}ms grace)"
            )
            held = self._last_result
            if held is not None:
                # Re-emit the previous target so the crop stays put.
                self._last_result = SelectionResult(
                    target_bbox=held.target_bbox,
                    primary=held.primary,
                    members=held.members,
                    mode=held.mode,
                    switched=False,
                    reason=reason,
                )
                return self._last_result
            # Lost on the very first decision, with no previous target to hold.
            return self._build_result(top, scored, switched=False, reason=reason)

        # Grace exhausted -- commit to the new best candidate.
        self._adopt(top)
        self._challenger = None
        self.switch_count += 1
        return self._build_result(
            top, scored, switched=True,
            reason=f"SWITCH: previous subject lost for > {config.SUBJECT_LOST_GRACE_MS}ms",
        )

    def _handle_no_candidates(self, dt_ms: float) -> Optional[SelectionResult]:
        """
        Nothing detected this frame at all (e.g. a static shot where even the
        motion fallback finds nothing). Keep the last target if we have one.
        """
        if self._primary is not None:
            self._primary.lost_for_ms += dt_ms
        if self._last_result is None:
            return None
        self._last_result = SelectionResult(
            target_bbox=self._last_result.target_bbox,
            primary=self._last_result.primary,
            members=self._last_result.members,
            mode=self._last_result.mode,
            switched=False,
            reason="no candidates this frame, holding last target",
        )
        return self._last_result

    # -- target region construction ----------------------------------------

    def _build_result(
        self, primary: ScoredRegion, scored: List[ScoredRegion], switched: bool, reason: str
    ) -> SelectionResult:
        if config.CROP_MODE == "cluster":
            target_bbox, members = self._build_cluster(primary, scored)
            mode = "cluster"
        else:
            target_bbox, members = primary.candidate.bbox, [primary]
            mode = "dominant"

        result = SelectionResult(
            target_bbox=target_bbox,
            primary=primary,
            members=members,
            mode=mode,
            switched=switched,
            reason=reason,
        )
        self._last_result = result
        return result

    def _build_cluster(self, primary: ScoredRegion, scored: List[ScoredRegion]):
        """
        Grow a region outwards from the primary subject, absorbing nearby
        candidates that are also scoring well.

        Merging is transitive -- the region itself is re-tested against the
        remaining pool after each absorption -- so a chain of interacting
        subjects (child -> ball -> dog) is captured even when the outer members
        are not individually close to the primary. CLUSTER_MAX_REGION_FRACTION
        stops that chain from swallowing the whole frame. The merge distance is
        computed per-video from the frame shape (see _cluster_distance_threshold).
        """
        w, h = self.frame_width, self.frame_height
        frame_area = float(w * h) or 1.0

        region: Bbox = primary.candidate.bbox
        members = [primary]
        pool = [
            s for s in scored
            if s is not primary and s.score >= primary.score * config.CLUSTER_MIN_SCORE_RATIO
        ]

        absorbed = True
        while absorbed:
            absorbed = False
            for s in list(pool):
                dist = normalized_center_distance(region, s.candidate.bbox, w, h)
                if dist > self.cluster_distance_threshold:
                    continue
                merged = union_bbox(region, s.candidate.bbox)
                if bbox_area(merged) / frame_area > config.CLUSTER_MAX_REGION_FRACTION:
                    continue  # would over-expand the crop; leave this one out
                region = merged
                members.append(s)
                pool.remove(s)
                absorbed = True

        return region, members

    # -- introspection ------------------------------------------------------

    @property
    def current_primary(self) -> Optional[_PrimaryState]:
        return self._primary

    def describe_state(self) -> str:
        """One-line state summary, for debugging and validation output."""
        if self._primary is None:
            return "primary=<none>"
        p = self._primary
        parts = [
            f"primary=(track_id={p.track_id} source={p.source} "
            f"class={p.class_name} score={p.score:.3f})"
        ]
        if p.lost_for_ms > 0:
            parts.append(f"lost_for={p.lost_for_ms:.0f}ms")
        if self._challenger is not None:
            parts.append(
                f"challenger=(track_id={self._challenger.track_id} "
                f"leading_for={self._challenger.leading_for_ms:.0f}ms)"
            )
        return " ".join(parts)
