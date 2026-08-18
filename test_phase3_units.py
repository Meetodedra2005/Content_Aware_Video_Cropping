"""
test_phase3_units.py
--------------------
Deterministic unit tests for the Phase 3 logic: subject selection, hysteresis,
the track-ID-reuse safeguard, cluster mode, and temporal smoothing.

These use synthetic ScoredRegion inputs rather than real video, deliberately.
The behaviours under test are *temporal state machine* behaviours -- "does the
crop refuse to switch when the lead is too small", "does the dead zone actually
freeze the crop" -- and those are impossible to assert precisely against real
footage, where you cannot control the score sequence. Real videos validate
whether the thresholds are tuned well; these tests validate that the mechanism
does what it claims. Both are needed.

Usage:
    python test_phase3_units.py
"""

from __future__ import annotations
from contextlib import contextmanager
from typing import List, Optional

from detection import CandidateRegion
from scoring import ScoredRegion
from subject_selector import SubjectSelector
from smoothing import CropTargetSmoother, ema_alpha
import config


FRAME_W, FRAME_H = 1280, 720
DT = 200.0  # ms between crop decisions, matches FRAME_SAMPLE_INTERVAL_MS


# ---------------------------------------------------------------------------
# tiny test harness (no pytest dependency -- requirements.txt stays minimal)
# ---------------------------------------------------------------------------

_results = []


def check(name: str, condition: bool, detail: str = "") -> None:
    _results.append((name, bool(condition), detail))
    status = "PASS" if condition else "FAIL"
    line = f"  [{status}] {name}"
    if detail:
        line += f"  --  {detail}"
    print(line)


@contextmanager
def config_override(**kwargs):
    """Temporarily override config values, restoring them afterwards."""
    saved = {k: getattr(config, k) for k in kwargs}
    for k, v in kwargs.items():
        setattr(config, k, v)
    try:
        yield
    finally:
        for k, v in saved.items():
            setattr(config, k, v)


def region(
    bbox,
    score: float,
    track_id: Optional[int] = None,
    source: str = "yolo",
    class_name: Optional[str] = "person",
    confidence: float = 0.8,
) -> ScoredRegion:
    """Build a ScoredRegion directly, bypassing detection/scoring."""
    return ScoredRegion(
        candidate=CandidateRegion(
            bbox=tuple(float(v) for v in bbox),
            confidence=confidence,
            source=source,
            class_name=class_name,
            track_id=track_id,
        ),
        score=score,
        breakdown={},
    )


def ranked(*regions: ScoredRegion) -> List[ScoredRegion]:
    """Sort regions the way InterestScorer does (highest score first)."""
    return sorted(regions, key=lambda s: s.score, reverse=True)


# ---------------------------------------------------------------------------
# 1. Hysteresis
# ---------------------------------------------------------------------------

def test_bootstrap_adopts_best_candidate():
    sel = SubjectSelector(FRAME_W, FRAME_H)
    a = region((100, 100, 200, 300), score=0.4, track_id=1)
    b = region((800, 100, 900, 300), score=0.6, track_id=2)
    res = sel.select(ranked(a, b), DT)
    check(
        "bootstrap adopts the highest-scoring candidate",
        res is not None and res.primary is b and res.switched,
        f"primary track_id={res.primary.candidate.track_id}",
    )


def test_small_lead_does_not_switch():
    """The real dataset1 case: two subjects 0.03 apart must not cause a switch."""
    sel = SubjectSelector(FRAME_W, FRAME_H)
    face = region((100, 100, 200, 200), score=0.535, track_id=1, source="face")
    other = region((800, 100, 900, 300), score=0.505, track_id=2)
    sel.select(ranked(face, other), DT)

    # Other now edges ahead, but only just -- exactly the flicker scenario.
    face2 = region((102, 101, 202, 201), score=0.505, track_id=1, source="face")
    other2 = region((800, 100, 900, 300), score=0.535, track_id=2)

    switched = False
    for _ in range(20):  # 4 seconds of a sustained but tiny lead
        res = sel.select(ranked(face2, other2), DT)
        switched = switched or res.switched
    check(
        "a 0.03 lead never switches subject (dataset1 flicker case)",
        not switched and sel.switch_count == 0,
        f"switch_count={sel.switch_count}, 4s of sustained 0.03 lead",
    )


def test_large_but_brief_lead_does_not_switch():
    sel = SubjectSelector(FRAME_W, FRAME_H)
    a = region((100, 100, 200, 300), score=0.60, track_id=1)
    b = region((800, 100, 900, 300), score=0.30, track_id=2)
    sel.select(ranked(a, b), DT)

    # b jumps well past the margin, but only for 400ms (< 500ms requirement).
    a2 = region((100, 100, 200, 300), score=0.30, track_id=1)
    b2 = region((800, 100, 900, 300), score=0.60, track_id=2)
    r1 = sel.select(ranked(a2, b2), DT)
    r2 = sel.select(ranked(a2, b2), DT)
    check(
        "a large lead held for only 400ms does not switch",
        not r1.switched and not r2.switched and r2.primary.candidate.track_id == 1,
        f"still following track_id={r2.primary.candidate.track_id}",
    )


def test_large_sustained_lead_switches():
    sel = SubjectSelector(FRAME_W, FRAME_H)
    a = region((100, 100, 200, 300), score=0.60, track_id=1)
    b = region((800, 100, 900, 300), score=0.30, track_id=2)
    sel.select(ranked(a, b), DT)

    a2 = region((100, 100, 200, 300), score=0.30, track_id=1)
    b2 = region((800, 100, 900, 300), score=0.60, track_id=2)
    switched_at = None
    for i in range(1, 6):
        res = sel.select(ranked(a2, b2), DT)
        if res.switched:
            switched_at = i * DT
            break
    check(
        "a large lead sustained past HYSTERESIS_DURATION_MS does switch",
        switched_at is not None and switched_at >= config.HYSTERESIS_DURATION_MS,
        f"switched after {switched_at}ms (requirement {config.HYSTERESIS_DURATION_MS}ms)",
    )


def test_interrupted_lead_resets_the_clock():
    """A challenger that loses its lead must start over, not resume."""
    sel = SubjectSelector(FRAME_W, FRAME_H)
    a_hi = region((100, 100, 200, 300), score=0.60, track_id=1)
    b_lo = region((800, 100, 900, 300), score=0.30, track_id=2)
    sel.select(ranked(a_hi, b_lo), DT)

    a_lo = region((100, 100, 200, 300), score=0.30, track_id=1)
    b_hi = region((800, 100, 900, 300), score=0.60, track_id=2)

    switched = False
    # Alternate: lead, no lead, lead, no lead... never sustained for 500ms.
    for _ in range(12):
        res = sel.select(ranked(a_lo, b_hi), DT)   # b leads (200ms)
        switched = switched or res.switched
        res = sel.select(ranked(a_hi, b_lo), DT)   # lead lost -> clock resets
        switched = switched or res.switched
    check(
        "an interrupted lead resets the hysteresis clock",
        not switched,
        "12 alternating lead/no-lead cycles produced no switch",
    )


# ---------------------------------------------------------------------------
# 2. Subject continuity / lost-subject grace
# ---------------------------------------------------------------------------

def test_lost_subject_held_during_grace():
    sel = SubjectSelector(FRAME_W, FRAME_H)
    a = region((100, 100, 200, 300), score=0.60, track_id=1)
    first = sel.select(ranked(a), DT)
    held_bbox = first.target_bbox

    # Subject a vanishes; only an unrelated subject b remains.
    b = region((900, 400, 1000, 600), score=0.55, track_id=2)
    res = sel.select(ranked(b), DT)  # 200ms lost, grace is 600ms
    check(
        "a briefly undetected subject holds its last crop target",
        not res.switched and res.target_bbox == held_bbox,
        f"held bbox {tuple(round(v) for v in res.target_bbox)}",
    )


def test_lost_subject_replaced_after_grace():
    sel = SubjectSelector(FRAME_W, FRAME_H)
    a = region((100, 100, 200, 300), score=0.60, track_id=1)
    sel.select(ranked(a), DT)

    b = region((900, 400, 1000, 600), score=0.55, track_id=2)
    switched_at = None
    for i in range(1, 8):
        res = sel.select(ranked(b), DT)
        if res.switched:
            switched_at = i * DT
            break
    check(
        "a permanently lost subject is replaced once grace expires",
        switched_at is not None and switched_at >= config.SUBJECT_LOST_GRACE_MS,
        f"replaced after {switched_at}ms (grace {config.SUBJECT_LOST_GRACE_MS}ms)",
    )


def test_track_id_reuse_is_not_treated_as_the_same_subject():
    """
    The dataset2 bug: ByteTrack gave the diver's face and the octopus the same
    track_id=5. An ID match with no spatial check would silently transfer the
    crop onto a different physical subject with no hysteresis at all.
    """
    sel = SubjectSelector(FRAME_W, FRAME_H)
    diver = region((100, 100, 200, 200), score=0.60, track_id=5, class_name="person")
    sel.select(ranked(diver), DT)

    # Same numeric ID reappears on the far side of the frame -- a recycled ID.
    octopus = region((950, 550, 1050, 650), score=0.60, track_id=5, class_name="teddy bear")
    res = sel.select(ranked(octopus), DT)
    check(
        "a recycled track_id far from the last sighting is not the same subject",
        not res.switched and res.target_bbox == diver.candidate.bbox,
        "crop held on the original subject instead of jumping to the reused ID",
    )


def test_untracked_motion_blob_keeps_continuity_spatially():
    """Motion-fallback candidates have track_id=None, so matching must be spatial."""
    sel = SubjectSelector(FRAME_W, FRAME_H)
    blob = region((400, 300, 500, 400), score=0.50, track_id=None,
                  source="motion", class_name=None, confidence=0.0)
    sel.select(ranked(blob), DT)

    moved = region((415, 308, 515, 408), score=0.50, track_id=None,
                   source="motion", class_name=None, confidence=0.0)
    distractor = region((1000, 100, 1100, 200), score=0.52, track_id=None,
                        source="motion", class_name=None, confidence=0.0)
    res = sel.select(ranked(moved, distractor), DT)
    check(
        "an untracked motion blob keeps continuity via spatial matching",
        not res.switched and res.primary is moved,
        "followed the moved blob, not the higher-scoring distractor",
    )


# ---------------------------------------------------------------------------
# 3. Cluster mode
# ---------------------------------------------------------------------------

def test_cluster_merges_nearby_high_scorers():
    with config_override(CROP_MODE="cluster"):
        sel = SubjectSelector(FRAME_W, FRAME_H)
        child = region((300, 300, 400, 500), score=0.60, track_id=1, class_name="person")
        dog = region((420, 380, 520, 500), score=0.45, track_id=2, class_name="dog")
        far_car = region((1100, 100, 1200, 200), score=0.50, track_id=3, class_name="car")
        res = sel.select(ranked(child, dog, far_car), DT)

        x1, y1, x2, y2 = res.target_bbox
        merged_both = x1 <= 300 and x2 >= 520
        check(
            "cluster mode merges two nearby interacting subjects",
            res.mode == "cluster" and len(res.members) == 2 and merged_both,
            f"members={len(res.members)} bbox={tuple(round(v) for v in res.target_bbox)}",
        )
        check(
            "cluster mode excludes a distant subject",
            far_car not in res.members and x2 < 1100,
            "the far car was not absorbed into the crop region",
        )


def test_cluster_excludes_low_scoring_neighbour():
    with config_override(CROP_MODE="cluster"):
        sel = SubjectSelector(FRAME_W, FRAME_H)
        primary = region((300, 300, 400, 500), score=0.60, track_id=1)
        weak_neighbour = region((420, 380, 520, 500), score=0.10, track_id=2)
        res = sel.select(ranked(primary, weak_neighbour), DT)
        check(
            "cluster mode ignores a nearby but low-scoring candidate",
            len(res.members) == 1 and res.target_bbox == primary.candidate.bbox,
            f"score ratio {0.10 / 0.60:.2f} < CLUSTER_MIN_SCORE_RATIO "
            f"{config.CLUSTER_MIN_SCORE_RATIO}",
        )


def test_cluster_merging_is_transitive():
    """
    A subject too far from the primary to merge directly must still be absorbed
    if the grown region reaches it (child -> ball -> dog). This is what makes
    clustering work for a spread-out group rather than just a pair.
    """
    with config_override(CROP_MODE="cluster"):
        sel = SubjectSelector(FRAME_W, FRAME_H)
        chain = [
            region((x, 300, x + 120, 500), score=0.60, track_id=i)
            for i, x in enumerate(range(60, 1160, 100))
        ]
        res = sel.select(ranked(*chain), DT)

        primary_bbox = chain[0].candidate.bbox
        # Distance from the PRIMARY alone (not the grown region) for each member.
        from geometry import normalized_center_distance
        far_members = [
            m for m in res.members[1:]
            if normalized_center_distance(primary_bbox, m.candidate.bbox, FRAME_W, FRAME_H)
            > sel.cluster_distance_threshold
        ]
        check(
            "cluster merging is transitive (absorbs beyond the primary's own reach)",
            len(res.members) > 2 and len(far_members) >= 1,
            f"{len(res.members)} members merged, {len(far_members)} of them "
            f"further from the primary than the merge distance itself",
        )


def test_cluster_area_cap_rejects_over_expansion():
    """
    Differential test: the SAME pair of subjects must merge under a normal area
    cap and be rejected under a tight one. Without the second half, an
    'area is under the cap' assertion could pass while the cap does nothing --
    the distance threshold would be the only thing ever rejecting a merge.
    """
    primary_box = (300, 300, 420, 500)
    neighbour_box = (440, 300, 560, 500)
    union_fraction = (260 * 200) / float(FRAME_W * FRAME_H)  # ~0.056

    def merged_member_count(cap: float) -> int:
        with config_override(CROP_MODE="cluster", CLUSTER_MAX_REGION_FRACTION=cap):
            sel = SubjectSelector(FRAME_W, FRAME_H)
            primary = region(primary_box, score=0.60, track_id=1)
            neighbour = region(neighbour_box, score=0.55, track_id=2)
            return len(sel.select(ranked(primary, neighbour), DT).members)

    generous = merged_member_count(0.55)          # union (0.056) well under cap
    tight = merged_member_count(union_fraction / 2)  # union exceeds cap

    check(
        "CLUSTER_MAX_REGION_FRACTION is what rejects an over-expanding merge",
        generous == 2 and tight == 1,
        f"same pair, both within merge distance: generous cap -> {generous} "
        f"members, tight cap -> {tight} member",
    )


def test_cluster_distance_adapts_to_aspect_ratio():
    """
    The merge criterion is "can both subjects fit in the portrait crop", so its
    value as a fraction of the frame diagonal must differ between a 16:9 source
    and an ultrawide one. A single hard-coded diagonal fraction cannot be right
    for both -- two of the dataset's videos are 2.35:1.
    """
    wide_16_9 = SubjectSelector(1920, 1080).cluster_distance_threshold
    uhd_16_9 = SubjectSelector(3840, 2160).cluster_distance_threshold
    ultrawide = SubjectSelector(3840, 1634).cluster_distance_threshold

    check(
        "cluster distance is identical across 16:9 resolutions",
        abs(wide_16_9 - uhd_16_9) < 1e-9,
        f"1080p {wide_16_9:.4f} == 4K {uhd_16_9:.4f} (depends on shape, not size)",
    )
    check(
        "cluster distance tightens on an ultrawide source",
        ultrawide < wide_16_9 - 0.02,
        f"16:9 {wide_16_9:.4f} vs 2.35:1 {ultrawide:.4f} "
        f"(a portrait crop is a smaller share of an ultrawide diagonal)",
    )


def test_dominant_mode_never_merges():
    with config_override(CROP_MODE="dominant"):
        sel = SubjectSelector(FRAME_W, FRAME_H)
        child = region((300, 300, 400, 500), score=0.60, track_id=1)
        dog = region((420, 380, 520, 500), score=0.45, track_id=2)
        res = sel.select(ranked(child, dog), DT)
        check(
            "dominant mode crops the primary subject only",
            res.mode == "dominant" and res.target_bbox == child.candidate.bbox,
            "no union with the neighbouring subject",
        )


# ---------------------------------------------------------------------------
# 4. Temporal smoothing
# ---------------------------------------------------------------------------

def test_ema_is_frame_rate_independent():
    """
    Same elapsed time and same time constant must converge to the same place
    regardless of how many steps it took. The dead zone is disabled here so the
    EMA itself is what is under test.
    """
    with config_override(SMOOTHING_DEADZONE_FRACTION=0.0):
        slow = CropTargetSmoother(FRAME_W, FRAME_H)
        fast = CropTargetSmoother(FRAME_W, FRAME_H)

        start = (600, 300, 700, 500)   # centre x = 650
        target = (700, 300, 800, 500)  # centre x = 750
        slow.update(start, 0.0)
        fast.update(start, 0.0)

        for _ in range(5):
            slow.update(target, 200.0)   # 5 x 200ms = 1000ms
        for _ in range(10):
            fast.update(target, 100.0)   # 10 x 100ms = 1000ms

        diff = abs(slow.current.center_x - fast.current.center_x)
        check(
            "EMA smoothing is frame-rate independent (time-constant based)",
            diff < 0.01,
            f"200ms steps -> {slow.current.center_x:.3f}, "
            f"100ms steps -> {fast.current.center_x:.3f}, diff={diff:.5f}px",
        )


def test_deadzone_freezes_crop_on_jitter():
    sm = CropTargetSmoother(FRAME_W, FRAME_H)
    sm.update((600, 300, 700, 500), 0.0)  # initial acquire (a cut)

    # Detector noise: the box breathes a few pixels either way, well inside the
    # dead zone (0.012 * 1280 = 15.4px).
    jitter = [(-4, 0), (3, -2), (-2, 3), (5, 1), (-5, -1), (2, 2)]
    for dx, dy in jitter:
        sm.update((600 + dx, 300 + dy, 700 + dx, 500 + dy), DT)

    check(
        "the dead zone fully freezes the crop under detector jitter",
        sm.smoothed_path_length == 0.0,
        f"raw target travelled {sm.raw_path_length:.1f}px, crop moved "
        f"{sm.smoothed_path_length:.1f}px",
    )


def test_crop_follows_genuine_movement():
    sm = CropTargetSmoother(FRAME_W, FRAME_H)
    sm.update((100, 300, 200, 500), 0.0)  # centre x = 150

    # Subject walks steadily right, 40px per decision -- well past the dead zone.
    for i in range(1, 16):
        x = 100 + 40 * i
        sm.update((x, 300, x + 100, 500), DT)

    final_target_cx = 100 + 40 * 15 + 50
    final_cx = sm.current.center_x
    check(
        "the crop still follows genuine sustained movement",
        final_cx > 400 and final_cx < final_target_cx,
        f"crop centre {final_cx:.0f} vs target {final_target_cx} "
        f"(follows, with deliberate lag)",
    )


def test_pan_speed_is_clamped():
    sm = CropTargetSmoother(FRAME_W, FRAME_H)
    sm.update((100, 300, 200, 500), 0.0)  # centre x = 150
    before = sm.current.center_x

    # Target teleports across the frame (bad detection / re-acquisition).
    sm.update((1100, 300, 1200, 500), DT)
    moved = abs(sm.current.center_x - before)
    max_step = config.MAX_PAN_SPEED_FRACTION_PER_SEC * FRAME_W * (DT / 1000.0)
    check(
        "a large target jump is bounded by the pan speed limit",
        moved <= max_step + 1e-6,
        f"moved {moved:.1f}px in {DT:.0f}ms, limit {max_step:.1f}px",
    )


def test_switch_produces_a_clean_cut():
    with config_override(SUBJECT_SWITCH_BEHAVIOR="cut"):
        sm = CropTargetSmoother(FRAME_W, FRAME_H)
        sm.update((100, 300, 200, 500), 0.0)
        out = sm.update((1000, 300, 1100, 500), DT, switched=True)
        check(
            "a confirmed subject switch cuts straight to the new subject",
            out.cut and abs(out.center_x - 1050.0) < 1e-6,
            f"crop centre landed exactly on the new subject ({out.center_x:.1f})",
        )


def test_stabilisation_ratio_reports_smoothing():
    sm = CropTargetSmoother(FRAME_W, FRAME_H)
    sm.update((600, 300, 700, 500), 0.0)
    # Noisy target: real drift plus jitter on top.
    offsets = [0, 25, -18, 40, -12, 55, -20, 70, -15, 85]
    for i, dx in enumerate(offsets):
        x = 600 + i * 10 + dx
        sm.update((x, 300, x + 100, 500), DT)
    check(
        "stabilisation_ratio shows the crop moved less than the raw target",
        0.0 < sm.stabilisation_ratio < 1.0,
        f"raw {sm.raw_path_length:.0f}px -> crop {sm.smoothed_path_length:.0f}px "
        f"(ratio {sm.stabilisation_ratio:.2f})",
    )


def test_ema_alpha_bounds():
    check(
        "ema_alpha stays within [0, 1] at extremes",
        ema_alpha(0.0, 350.0) == 0.0
        and 0.0 < ema_alpha(350.0, 350.0) < 1.0
        and ema_alpha(100000.0, 350.0) <= 1.0
        and ema_alpha(200.0, 0.0) == 1.0,
        "dt=0 -> no movement; tau=0 -> no smoothing",
    )


# ---------------------------------------------------------------------------

TESTS = [
    ("Hysteresis", [
        test_bootstrap_adopts_best_candidate,
        test_small_lead_does_not_switch,
        test_large_but_brief_lead_does_not_switch,
        test_large_sustained_lead_switches,
        test_interrupted_lead_resets_the_clock,
    ]),
    ("Subject continuity", [
        test_lost_subject_held_during_grace,
        test_lost_subject_replaced_after_grace,
        test_track_id_reuse_is_not_treated_as_the_same_subject,
        test_untracked_motion_blob_keeps_continuity_spatially,
    ]),
    ("Cluster mode", [
        test_cluster_merges_nearby_high_scorers,
        test_cluster_excludes_low_scoring_neighbour,
        test_cluster_merging_is_transitive,
        test_cluster_area_cap_rejects_over_expansion,
        test_cluster_distance_adapts_to_aspect_ratio,
        test_dominant_mode_never_merges,
    ]),
    ("Temporal smoothing", [
        test_ema_is_frame_rate_independent,
        test_deadzone_freezes_crop_on_jitter,
        test_crop_follows_genuine_movement,
        test_pan_speed_is_clamped,
        test_switch_produces_a_clean_cut,
        test_stabilisation_ratio_reports_smoothing,
        test_ema_alpha_bounds,
    ]),
]


def main() -> int:
    print("Phase 3 unit tests -- subject selection, hysteresis, clustering, smoothing")
    print(f"(frame {FRAME_W}x{FRAME_H}, decision interval {DT:.0f}ms)\n")

    for group, tests in TESTS:
        print(f"{group}:")
        for fn in tests:
            fn()
        print()

    passed = sum(1 for _, ok, _ in _results if ok)
    total = len(_results)
    print(f"{passed}/{total} checks passed")
    if passed != total:
        print("\nFAILED:")
        for name, ok, detail in _results:
            if not ok:
                print(f"  - {name} ({detail})")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
