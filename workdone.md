# workdone.md — Project progress

Living status document. Updated after every meaningful milestone.

**Last updated:** 2026-08-18 — end of Phase 3 implementation and validation.

---

## Status at a glance

| Phase | Scope | Status |
|---|---|---|
| 1 | Environment + project setup | ✅ Complete |
| 2 | Detection + tracking + interest scoring | ✅ Complete, validated on real data |
| 3 | Subject selection, hysteresis, clustering, smoothing | ✅ **Complete, validated on real data** |
| 4 | 9:16 crop window + interpolation | ⬜ Not started |
| 5 | Rendering + FFmpeg audio mux | ⬜ Not started |
| 6 | Tuning, polish, packaging | ⬜ Not started |

---

## Environment

Verified working on this machine (no `venv` — packages are installed globally
and match the pinned versions exactly):

| Component | Required | Installed |
|---|---|---|
| opencv-python | 4.13.0.92 | 4.13.0 ✅ |
| numpy | 2.4.4 | 2.4.4 ✅ |
| ultralytics | 8.4.121 | 8.4.121 ✅ |
| ffmpeg | on PATH | 7.1.1-essentials ✅ |
| YOLOv8n weights | `src/yolov8n.pt` | present ✅ |

⚠️ **Do not upgrade OpenCV to 5.x.** `CascadeClassifier` (used for
face-priority refinement) broke in 5.0.0.

### Project relocation

The project now lives at `C:\Users\kalar\Downloads\Meet\video_cropper`. The
handover's `D:\...-Aware` path no longer exists — any absolute path from the
old documentation is stale.

Dataset folders are `data/Dataset1/` and `data/Dataset2/` (capitalised; the
handover wrote them lowercase — irrelevant on Windows, would matter on Linux).

### Datasets present

- **Dataset 1** — 11 videos (single primary subject)
- **Dataset 2** — 10 videos (multiple subjects, importance must be inferred)

Spread: 1280×720 → 3840×2160, 23.98 → 30 fps, 56 s → 194 s.

---

## Phase 3 — what was built

Phase 3 was reported as "started" in the handover, but **`subject_selector.py`
was not on disk** — the previous session's code was never saved. It was written
from scratch this session.

### New files

| File | Purpose |
|---|---|
| `src/subject_selector.py` | Subject re-identification, hysteresis state machine, lost-subject grace, cluster merging |
| `src/smoothing.py` | EMA + dead zone + pan speed clamp + cut-on-switch |
| `src/test_phase3_units.py` | 24 deterministic unit tests, no video needed |
| `src/test_selection.py` | Real-video validation harness with metrics + debug overlay |
| `src/sweep_datasets.py` | Robustness sweep across every dataset video |

### Modified files

| File | Change |
|---|---|
| `src/config.py` | Added Phase 3 parameters (matching, grace, cluster, smoothing); replaced `CLUSTER_DISTANCE_THRESHOLD` with the aspect-adaptive `CLUSTER_DISTANCE_FRACTION_OF_CROP`; added `FLOW_MAX_WIDTH`, `PERSISTENCE_SATURATION_MS`, `MOTION_SATURATION_FRACTION_PER_SEC` |
| `src/scoring.py` | Three defect fixes (see below); `InterestScorer` now takes `fps` |
| `src/subject_selector.py` | Derives the cluster merge distance per video from frame shape |
| `src/generate_test_video.py` | Output path fix (see below) |

---

## Bugs found and fixed

Five defects were found this session. Four were pre-existing Phase 2 issues
surfaced by Phase 3's need to run whole videos repeatedly; one was introduced
and caught during this session's own work.

### BUG-1 — Optical flow ran at full resolution *(pre-existing, performance)*

**Found:** reviewing `scoring.py` before building on it.

**Problem.** `_compute_optical_flow_magnitude` ran dense Farneback flow on the
**full-resolution** frame, silently cancelling out the `DETECTION_MAX_WIDTH`
optimisation on 4K sources. Farneback cost scales with pixel count and is far
more expensive per pixel than YOLO inference — yet only a *region average* is
ever consumed from the result.

**Fix.** Compute flow on a copy no wider than `FLOW_MAX_WIDTH` (480); map
bboxes into flow-map coordinates when sampling.

**Measured on real 4K frames (3840×2160):**

| | ms/frame |
|---|---|
| Before (full-res flow) | 1578.3 |
| After (480px flow) | 27.0 |

**58× faster.** Before the fix, flow alone would have cost ~26 minutes per
minute of 4K footage.

---

### BUG-2 — Motion score was resolution-, scale- and fps-dependent *(introduced by BUG-1's fix, then fixed)*

**Found:** verifying the claim that downscaling flow "costs no accuracy". It
did not hold.

**Problem.** Farneback reports displacement in **pixels of the image it was
given**. Downscaling 1920→480 shrinks every magnitude 4×, and the normalisation
`min(1.0, avg / 15.0)` used a fixed pixel divisor — so BUG-1's fix quietly
made the system *underestimate motion by up to 4×*.

Measured underestimation on a real 1080p clip:

| Region | Full-res flow | 480px flow |
|---|---|---|
| centre | 0.2389 | 0.2062 |
| small/left | 0.3110 | **0.0790** |
| wide | 0.1669 | 0.0785 |

The same flaw also made the score depend on source resolution and frame rate.

**Fix.** Normalise as *fraction of frame width per second*
(`avg / flow_map_width × fps`), against
`MOTION_SATURATION_FRACTION_PER_SEC = 0.30`. See [logic.md D10](logic.md#d10).

**Verified.** Identical content delivered at 720p, 1080p and 4K now scores
within **0.0002**:

| Region | 720p src | 1080p src | 4K src | max diff |
|---|---|---|---|---|
| centre | 0.5319 | 0.5317 | 0.5318 | 0.0002 |
| small/left | 0.2057 | 0.2057 | 0.2057 | 0.0000 |
| wide | 0.2043 | 0.2044 | 0.2043 | 0.0001 |

**Known residual (documented, not a defect).** Flow computed at *different*
resolutions still disagrees for large-displacement regions, because Farneback's
`winsize=15, levels=3` cannot track displacements beyond ~`winsize × 2^levels`
px — full resolution *under*-reports fast motion. The pipeline always runs flow
at a fixed 480 px, so this never arises in practice, and the downscaled estimate
is the more accurate one. Small-motion regions agree to 0.003, confirming the
normalisation itself is correct.

---

### BUG-3 — Track persistence grew without bound *(pre-existing, correctness)*

**Problem.** Persistence was normalised against `_max_persistence_seen`, a
running maximum that only ever increased. On a long video the longest-lived
track drove the denominator up until every other candidate's persistence
collapsed towards zero — the component stopped discriminating, and the
incumbent's score advantage grew purely as a function of elapsed video length,
making hysteresis progressively harder to satisfy.

**Fix.** Saturate at `PERSISTENCE_SATURATION_MS` (2000 ms) of continuous
tracking, converted to frames per-video. Bounded, comparable, fps-independent.

---

### BUG-4 — `CLUSTER_DISTANCE_THRESHOLD` was far too tight *(pre-existing, tuning)*

**Found:** cluster mode merged on only 3% of decisions on a person+dog clip —
suspiciously close to doing nothing.

**Diagnosis (measured, not guessed).** Instrumented every rejected neighbour on
`Dataset2/W23wqmMco6E.mp4`, 356 candidates examined:

| Rejection reason | Count | Share |
|---|---|---|
| too far away | 267 | **75.0%** |
| score ratio too low | 77 | 21.6% |
| merged | 12 | 3.4% |

Distance was the binding constraint, not score (score ratio median 0.77 against
a 0.6 threshold — never close to binding). Distance median 0.28, **closest
decile 0.16** — just outside the 0.15 threshold.

**Fix (two stages).** First retuned 0.15 → 0.25 from geometry rather than
guesswork. Then, on discovering that the "right" diagonal fraction is itself
aspect-ratio dependent (0.276 on 16:9 but 0.220 on the dataset's 2.35:1
ultrawide clips), replaced the constant entirely: config now states
`CLUSTER_DISTANCE_FRACTION_OF_CROP = 0.9` — a fraction of the *portrait crop
width* — and `SubjectSelector` converts it to a per-video threshold from the
actual frame shape. On 16:9 this reproduces 0.248. See
[logic.md D17](logic.md#d17).

**Result on the person+dog clip:**

| | Before (0.15) | After (0.25) |
|---|---|---|
| decisions that merged | 3% | **79%** |
| mean cluster members | 1.08 | 1.87 |
| subject switches | 0 | 0 |
| decisions frozen by dead zone | 35% | **42%** |

Clustering became useful *and* stability slightly improved.

**Honest caveat on the aspect-ratio stage.** On the two ultrawide clips
(`ejx06woQGA0`, `Kfj1SJBaeuQ`) the change was **empirically neutral** — merge
rate, switch count and stabilisation ratio were unchanged over the first 8 s,
because the merges happening there were already inside the tighter bound. It is
adopted because it removes a constant that is provably wrong for 2 of 21
videos, not because it produced a measured gain on this dataset.

---

### BUG-5 — `generate_test_video.py` wrote to a cwd-relative path *(pre-existing, minor)*

**Problem.** `OUTPUT_PATH = "data/synthetic_test.mp4"` is relative to the
working directory, but the documented way to run it is from inside `src/` —
where `src/data/` does not exist. `cv2.VideoWriter` **fails silently** (returns
an unopened writer rather than raising), so it printed a success message having
written nothing.

**Fix.** Resolve the path relative to `__file__`, create the directory, and
raise if the writer will not open.

---

## Tests performed

### 1. Unit tests — `test_phase3_units.py`

**24/24 passing.** Synthetic inputs, no video required. These validate that the
*mechanisms* behave as claimed — behaviours impossible to assert precisely
against real footage, where the score sequence cannot be controlled.

**Hysteresis**
- bootstrap adopts the highest-scoring candidate
- **a 0.03 lead never switches** — the real Dataset 1 flicker case, 4 s sustained
- a large lead held only 400 ms does not switch
- a large lead sustained past 500 ms does switch (fired at exactly 600 ms)
- an interrupted lead resets the clock (12 alternating cycles, no switch)

**Subject continuity**
- a briefly undetected subject holds its last crop target
- a permanently lost subject is replaced once grace expires (at 600 ms)
- **a recycled `track_id` far from its last sighting is not the same subject** —
  the Dataset 2 ID-reuse bug, as a regression test
- an untracked motion blob keeps continuity via spatial matching, and is not
  stolen by a higher-scoring distractor

**Cluster mode**
- merges two nearby interacting subjects; excludes a distant one
- ignores a nearby but low-scoring candidate
- **merging is transitive** — 4 members merge, 1 of them further from the
  primary than the merge distance itself
- **`CLUSTER_MAX_REGION_FRACTION` is what rejects an over-expanding merge** —
  differential test: the same pair merges under a generous cap and is rejected
  under a tight one, proving the cap (not the distance threshold) did the work
- **the merge distance adapts to aspect ratio** — identical across 16:9
  resolutions (1080p 0.2482 == 4K 0.2482, so it tracks frame *shape*, not size)
  and tighter on a 2.35:1 source (0.1982)

**Temporal smoothing**
- **EMA is frame-rate independent** — 5×200 ms and 10×100 ms converge identically
  (744.257 vs 744.257, diff `0.00000` px)
- **the dead zone fully freezes the crop** under jitter — raw target moved
  43.4 px, crop moved 0.0 px
- the crop still follows genuine sustained movement, with deliberate lag
- a large jump is bounded by the pan speed limit (153.6 px in 200 ms, exactly at
  the limit)
- a confirmed switch cuts exactly onto the new subject
- `stabilisation_ratio` reports real smoothing (605 px raw → 170 px crop)
- `ema_alpha` stays in `[0, 1]` at extremes

> One test was rewritten after review: the original cluster-cap test passed at
> 9% frame area against a 55% cap — it asserted something true without ever
> exercising the cap. Replaced by the differential test above.

### 2. Real footage — `test_selection.py`

**Dataset 1 — `2FgBOgck_K0.mp4`** (1280×720, 23.98 fps, 26 s, interview)

| Metric | Value | Reading |
|---|---|---|
| crop decisions | 125 | |
| subject switches | **1** | one shot change, correctly handled |
| primary source mix | face 110, yolo 12, motion 3 | face-priority carrying the clip |
| stabilisation ratio | **0.583** | 42% of raw travel absorbed |
| eased step | mean 24.3 px (1.90%), max 128.3 px | under the 160.2 px pan limit |
| decisions frozen | **22%** | dead zone genuinely holding still |
| cuts | 1 (311.6 px) | intentional, after full 600 ms grace |

The single switch is correct behaviour: the subject vanished, the crop held for
the entire 600 ms grace period, then committed with a cut.

**Dataset 2 — `lRrkaLTVHrs.mp4`** (1920×1080, 25 fps, diver + octopus)

| Metric | dominant | cluster |
|---|---|---|
| subject switches (35 s) | 2 | 2 |
| distinct source/class/ID labels | **23** | 23 |
| stabilisation ratio | 0.501 | 0.460 |
| decisions that merged | 0% | **50%** (mean 2.45 members) |

**23 distinct labels, only 2 switches.** YOLO continuously relabelled and
re-IDed the same physical subject and alternated between `motion` and `yolo`
sources — and the crop stayed locked on. This is the clearest validation of
both the class-agnostic scoring (D8) and the spatial-first matching (D15).

**Dataset 2 — `W23wqmMco6E.mp4`** (1280×720, person + dog — the cluster case)

| Metric | dominant | cluster |
|---|---|---|
| subject switches (30 s) | **0** | **0** |
| decisions that merged | 0% | **81%** (mean 1.88, max 3) |
| stabilisation ratio | 0.663 | 0.624 |
| eased step mean | 0.78% of width | 1.10% |
| decisions frozen | 36% | **41%** |

**Dataset 2 — `kPjiX5mu_aM.mp4`** (3840×2160 — the 4K path)

Ran clean. 0 switches, 70% merged, stabilisation 0.405. Primary source was
`motion` on 36 of 37 decisions — YOLO barely detected anything in this kite
footage, and the motion fallback (D6) carried the entire clip. 10 s of 4K
processed in 55 s.

### 3. Synthetic smoke test

`generate_test_video.py` → `test_selection.py`: 25 decisions, 0 switches,
stabilisation 0.772, exercising the motion-fallback path as intended.

### 4. Robustness sweep — `sweep_datasets.py`

See [Sweep results](#sweep-results) below.

---

## Sweep results

`python sweep_datasets.py --seconds 8 --mode cluster` — first 8 s of all 21
videos. Full output in `output/sweep_cluster.txt`.

**All 21 videos processed without error.**

| Dataset 1 | resolution | fps | sw/min | stab | frozen | merged | step% | source |
|---|---|---|---|---|---|---|---|---|
| 2FgBOgck_K0 | 1280x720 | 23.98 | 0.0 | 0.574 | 34% | 18% | 1.73% | face |
| 9EzLjffjY2E | 1920x1080 | 25.00 | 0.0 | 0.446 | 0% | 28% | 2.51% | yolo |
| BuRf6r0LuL8 | 1920x1080 | 23.98 | 0.0 | 0.684 | 11% | 44% | 2.21% | yolo |
| JqNjeNeJzuA | 1920x1080 | 25.00 | 7.5 | 0.444 | 8% | 48% | 4.05% | motion |
| LbNP0FUItjI | 1920x1080 | 23.98 | 0.0 | 0.485 | 3% | 55% | 4.11% | motion |
| Z7PlUGbsXlQ | 1920x1080 | 25.00 | 0.0 | 0.479 | 13% | 52% | 1.56% | yolo |
| ejx06woQGA0 | **3840x1634** | 23.98 | **15.1** | 0.218 | 12% | 44% | 1.73% | motion |
| iQXes-d-hUU | 3840x2160 | 29.97 | 0.0 | 0.415 | 50% | 61% | 1.46% | motion |
| o9tzeZckDgE | 3840x2160 | 29.97 | 7.5 | 0.402 | 0% | 93% | 3.88% | motion |
| vF2mmOwXTgE | 1920x1080 | **59.49** | 0.0 | 0.435 | 8% | 80% | 1.27% | yolo |
| yDOtjJ_qZUw | 3840x2160 | 29.97 | 0.0 | 0.520 | 47% | 65% | 0.58% | yolo |

| Dataset 2 | resolution | fps | sw/min | stab | frozen | merged | step% | source |
|---|---|---|---|---|---|---|---|---|
| A1GJyyJzpCo | 1920x1080 | 23.98 | 7.5 | 0.537 | 3% | 42% | 3.71% | motion |
| AnhaMuajCVU | 1920x1080 | 30.00 | 7.5 | 0.484 | 0% | 18% | 3.09% | yolo |
| Bx779A5USTg | 1920x1080 | 30.00 | 7.5 | 0.293 | 39% | 10% | 0.95% | yolo |
| Kfj1SJBaeuQ | **3840x1600** | 24.00 | 7.5 | 0.333 | 74% | 31% | 0.76% | yolo |
| S3r4CFtv9uU | 1280x720 | 25.00 | 7.5 | 0.432 | 29% | 0% | 2.04% | yolo |
| W23wqmMco6E | 1280x720 | 25.00 | 0.0 | 0.575 | 11% | 64% | 1.78% | yolo |
| kPjiX5mu_aM | 3840x2160 | 29.97 | 0.0 | 0.481 | 0% | 67% | 3.52% | motion |
| lRrkaLTVHrs | 1920x1080 | 25.00 | 0.0 | 0.420 | 3% | 30% | 3.45% | yolo |
| luH-rOYixY8 | 1920x1080 | 25.00 | 7.5 | 0.397 | 0% | 55% | 3.21% | motion |
| xr58q9cZCK4 | 3840x2160 | 23.98 | 0.0 | 0.644 | 19% | 66% | 2.18% | yolo |

### Reading the sweep

- **Switching is well controlled.** 11 of 21 videos had *zero* subject switches.
  `sw/min = 7.5` is the arithmetic signature of exactly **one** switch in an 8 s
  window, which describes 9 more videos. Only `ejx06woQGA0` had two.
- **Smoothing engages everywhere.** Stabilisation ratio ranged 0.218–0.684 —
  never near 1.0, so the smoother is absorbing real movement on every single
  video, not just the easy ones.
- **The dead zone adapts to content.** 74% frozen on the near-static ultrawide
  clip, 0% on fast-moving ones. That spread is the intended behaviour: it holds
  still when the subject does and follows when it moves.
- **All three detection sources carry real work.** Primary source was `yolo` on
  11 videos, `motion` on 9, `face` on 1 — confirming the fallback (D6) and face
  refinement (D7) are load-bearing, not decorative.
- **Format coverage held.** 720p → 4K, 23.98 → 59.49 fps, 16:9 → 2.40:1
  ultrawide, all processed without error.

**Caveat.** This sweep ran with the interim fixed `0.25` threshold, before the
aspect-adaptive change. For the 19 16:9 videos the difference is 0.25 vs 0.2482
(negligible). The two ultrawide clips were re-tested individually afterwards and
produced **identical** merge rates, switch counts and stabilisation ratios.

**Note.** `ejx06woQGA0` is the weakest result — 2 switches and the lowest
stabilisation ratio (0.218). It is 2.35:1 ultrawide *and* motion-fallback
driven. Worth a closer look in Phase 6.

---

## Validation status

| Claim | Evidence |
|---|---|
| Hysteresis prevents flicker | Unit test on the real 0.03 gap; 0 switches on person+dog over 30 s |
| Lost-subject grace works | Unit tests both sides of the boundary; observed firing correctly on Dataset 1 |
| Track-ID reuse is handled | Regression unit test; 23 labels → 2 switches on the real clip |
| Cluster mode merges interacting subjects | 81% merge rate on person+dog; transitivity and cap unit-tested |
| Smoothing is fps-independent | Unit test converges to `1e-5` px across two decision rates |
| Dead zone produces a still camera | 22–41% of decisions fully frozen on real footage |
| Class-agnostic scoring is robust | 23 distinct labels, one subject, 2 switches |
| Motion scoring is resolution-independent | 720p/1080p/4K agree to 0.0002 |
| 4K path works | `kPjiX5mu_aM.mp4` (3840×2160) processed clean |

---

## Known limitations / carried into later phases

1. **No shot-boundary detection.** Hard cuts in source footage are handled
   *indirectly* — the subject disappears, grace expires, the system cuts. It
   works, but costs up to 600 ms of holding a stale target. Explicit scene-cut
   detection would react immediately. → Phase 6.
2. **Haar face detection is frontal-only.** Profile views fall back to the
   person box. Degrades gracefully; a DNN face detector would be better but
   adds a dependency.
3. **~~Cluster thresholds tuned on 16:9 sources.~~** *Resolved this session* —
   the merge distance is now derived per video from the frame's own shape
   (`CLUSTER_DISTANCE_FRACTION_OF_CROP`), so 16:9 and the two ultrawide clips
   each get the geometrically correct value. The remaining caveat is that
   `CLUSTER_MIN_SCORE_RATIO` and `CLUSTER_MAX_REGION_FRACTION` are still
   hand-set constants that have only been sanity-checked, not tuned against
   measurements the way the distance was.
4. **Farneback pyramid depth** under-reports very fast motion at high input
   resolutions. Not triggered in practice (see BUG-2 residual).
5. **Spatial matching can in principle "drift" between subjects.** Tier 3 of
   `_find_match` (nearest centre, within `SUBJECT_MATCH_DISTANCE_THRESHOLD` =
   0.20 of the diagonal) means that if the followed subject vanishes and a
   *different* subject happens to sit within that radius, the selector matches
   it as the incumbent — so the crop transfers with no hysteresis applied.
   This is the price of supporting ID-less motion blobs; requiring a track ID
   would break the fallback path entirely. It is bounded by the distance
   threshold, and not observed in practice: on the two-person interview the
   subjects sit ~0.35 diagonal apart and the crop held subject 1 for the whole
   clip apart from the one genuine shot change. Worth re-checking in Phase 6 on
   footage with closely-spaced subjects.
6. **No `venv` in the relocated project.** Packages are global and correct, but
   a venv would make the environment reproducible for submission. → Phase 6.
7. **Performance.** ~5.5× slower than realtime on 4K. Fine for offline
   processing; would need attention only if realtime were a requirement.

---

## Next steps — Phase 4 (cropping logic)

1. Compute a 9:16 window from `SmoothedTarget`, sized to contain the target
   region with padding.
2. Clamp the window to frame boundaries — **carefully**: naive clamping
   re-introduces jitter when a subject sits near an edge, because the clamp
   fights the smoother. The clamp likely belongs *before* smoothing, or the
   smoother needs to be told its target was constrained.
3. Handle a target region wider than the 9:16 window (zoom out vs. crop
   through) — relevant for cluster mode, where merged regions are wide by
   construction.
4. Interpolate crop coordinates for every frame between decision points.
5. Extend `test_selection.py` to overlay the actual 9:16 window, and add a
   Phase 4 metric for time spent clamped against an edge.

Phase 5 then applies the crop per frame and muxes original audio via FFmpeg
(`cv2.VideoWriter` cannot carry audio — see [logic.md D23](logic.md)).
