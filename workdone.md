# workdone.md — Project progress

Living status document. Updated after every meaningful milestone.

**Last updated:** 2026-08-19 — Phase 6. All six phases complete.

---

## Status at a glance

| Phase | Scope | Status |
|---|---|---|
| 1 | Environment + project setup | ✅ Complete |
| 2 | Detection + tracking + interest scoring | ✅ Complete, validated on real data |
| 3 | Subject selection, hysteresis, clustering, smoothing | ✅ **Complete, validated on real data** |
| 4 | 9:16 crop window + per-frame path | ✅ **Complete, validated on real data** |
| 5 | Rendering + FFmpeg audio mux | ✅ **Complete, validated on real data** |
| 6 | Tuning, polish, packaging | ✅ **Complete** |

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

## Phase 4 — what was built

### New files

| File | Purpose |
|---|---|
| `src/cropping.py` | `CropWindowCalculator` — 9:16 window sizing, edge clamping, oversized-target handling |
| `src/pipeline.py` | `ReframingPipeline` — the whole pass, yielding a crop window per frame (what Phase 5 will render from) |
| `src/test_phase4_units.py` | 15 unit tests for the window geometry |
| `src/test_cropping.py` | Phase 4 validation on real video + silent portrait preview render |

### Modified files

| File | Change |
|---|---|
| `src/config.py` | `CROP_ZOOM_ENABLED`, `CROP_PADDING_FRACTION`, `CROP_MIN_HEIGHT_FRACTION` |
| `src/generate_test_video.py` | Added the `edges` scenario (see BUG-8) |

### Two design decisions worth restating

**The clamp runs before smoothing, not after** ([logic.md D25](logic.md#d25)).
Clamping the finished window instead makes the smoother and the clamp fight at
frame edges — the window vibrates rather than settling, and the smoother's state
drifts away from where the camera actually is. Measured payoff: on the
edge-traverse clip, 44% of frames are pinned against a side edge and the
post-smoothing safety clamp fires on **0%** of them.

**There is no interpolation stage** ([logic.md D24](logic.md#d24)). The plan
called for interpolating crop coordinates between decision points; running the
smoother once per frame does the same job with no lookahead, no buffering, and
no velocity seams at decision boundaries. Decisions are still sampled at 200 ms
— only the easing became per-frame.

---

## Phase 6 — what was built

### New files

| File | Purpose |
|---|---|
| `src/batch.py` | Render a whole folder in one command; one failure does not stop the run |
| `src/.gitignore` | Stops bytecode, weights and rendered output being committed |
| `HANDOVER.md` | Full project handover — decisions, logic, status, what remains |

### Repo hygiene

- `__pycache__/*.pyc` and `yolov8n.pt` removed from version control (weights are
  ~6MB and Ultralytics re-downloads them on demand). The tracked file list is now
  source and documentation only.
- Rendered output and generated test clips are gitignored — all reproducible.

### Batch rendering

```bash
python batch.py ../data/Dataset1 -o ../output/dataset1 --mode cluster
```

Renders every video in a folder, **continues past a failure** rather than losing
the rest of the run, prints a per-video summary table, supports `--skip-existing`
to resume an interrupted batch, and exits non-zero if anything failed. It refuses
to write into the input folder, which would otherwise pick outputs back up as
inputs on a re-run.

---

## Phase 5 — what was built

The project is now end-to-end. One command takes a landscape video and produces
a finished 9:16 portrait video with the original audio:

```bash
python render.py ../data/Dataset1/2FgBOgck_K0.mp4 -o ../output/final.mp4
```

### New files

| File | Purpose |
|---|---|
| `src/renderer.py` | `PortraitRenderer` — streams frames into FFmpeg, muxes audio, plus `probe_source` and output sizing |
| `src/render.py` | **The end-to-end CLI**, including post-render verification |
| `src/test_phase5_units.py` | 17 unit tests for the encode/mux decisions |

### Modified files

| File | Change |
|---|---|
| `src/config.py` | `OUTPUT_HEIGHT`, `H264_CRF`, `H264_PRESET`, `AUDIO_BITRATE` |
| `RUNNING.md` | Rewritten around `render.py`; the manual ffmpeg workaround is gone |

### The three things that carry correctness

**Exact rational frame rate.** FFprobe's `r_frame_rate` (`24000/1001`) goes to
FFmpeg verbatim, for both input and output timebase. A float — even OpenCV's
full-precision one — puts an error in every frame's duration that accumulates
into audible drift. The dataset contains 24000/1001, 30000/1001, 60000/1001,
25/1 and 24/1. See [logic.md D28](logic.md#d28).

**No `-shortest` on a full render.** See BUG-9 below — this was actively
destroying audio.

**Post-render verification.** Every failure mode here yields a file that opens
and plays: audio silently missing, frame rate subtly wrong, frames dropped. The
output is probed and checked against the source, and `render.py` exits non-zero
on any mismatch.

---

## Bugs found and fixed

Twelve defects across Phases 3–6. Four were pre-existing Phase 2 issues surfaced
by the need to run whole videos repeatedly; the rest were introduced and caught
during this session's own work. BUG-6 to BUG-8 are Phase 4, BUG-9 is Phase 5, BUG-10 to BUG-12 were found
during the Phase 6 bug hunt -- including one that destroyed data and one that
caused real audio desync.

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

### BUG-6 — Full-height windows reported as clamped on every frame *(Phase 4, found by unit test)*

**Problem.** `_clamp_axis` used `if window_size >= frame_size`. With zoom
disabled the window height is *exactly* the frame height, so this branch fired on
every frame of every video and set `clamped_y = True` unconditionally — making
the "how often are we pinned to an edge" diagnostic useless before it was ever
used.

**Fix.** Strict `>`. When the window exactly fills an axis there is one legal
position and the normal range check accepts it without flagging.

---

### BUG-7 — The clamping metric measured the wrong clamp *(Phase 4, instrumentation)*

**Problem.** The harness reported clamping from the finished `CropWindow`'s
flags. But clamping deliberately happens *before* smoothing
([logic.md D25](logic.md#d25)), so those flags describe only the post-smoothing
safety net — which by design almost never fires.

This was not a cosmetic issue. It reported **0.0% clamping on a clip whose
subject spends 44% of its frames pinned against a frame edge**, and would have
supported the false conclusion that edge clamping never happens in practice and
needed no validation.

**Fix.** `clamp_target_bbox()` now returns its clamp flags, the pipeline carries
them on `FrameCrop`, and the harness reports the pre-smoothing clamp as the real
signal — keeping the post-smoothing count as a separate "rescue" line that should
stay near zero (it measures 0.0%, confirming the ordering works).

Vertical clamping is additionally reported as **n/a** when the window is full
frame height, since "the desired centre was moved" is then trivially true on
every frame and carries no information.

---

### BUG-8 — No dataset video exercised edge clamping *(Phase 4, test coverage)*

**Problem.** Edge clamping is the main new failure mode in Phase 4, and every
one of the 21 dataset videos reported 0% clamping — their subjects all stay
comfortably mid-frame. The path had unit tests but had never run on actual video.

**Fix.** Added an `edges` scenario to `generate_test_video.py`: one subject
sweeping into the extreme left and right of frame. The sweep is a cosine rather
than a linear ramp so the subject *decelerates into and dwells at* each edge — a
linear pass touches the boundary for a single frame and would not reveal whether
the crop settles against the edge or vibrates against it.

Immediately paid for itself: it produced the 44%-clamped measurement that
exposed BUG-7, and the containment shortfall documented under Known Limitations.


---

### BUG-9 — `-shortest` was silently truncating real audio *(Phase 5, found by measurement)*

**Found:** investigating why the interim manual workaround produced a file
0.055s shorter than its source. The assumption was a dropped frame.

**Diagnosis.** It was not a dropped frame. Measuring the source's streams
separately:

| | interview clip | person+dog clip |
|---|---|---|
| video stream | 26.067s | 56.320s |
| **audio stream** | **26.122s** | **56.378s** |
| container reports | 26.122s | 56.378s |
| frames: ffprobe / OpenCV read | 625 / **625** | 1408 / **1408** |

OpenCV read every frame — nothing was dropped, and the rendered video was
exactly the right length. The source's **audio genuinely runs past its last
video frame**, and the container reports the longer of the two as the duration.
`-shortest` was cutting that tail off.

**Fix.** `-shortest` is not used on a full render. It is applied only for
`--max-seconds`, where the audio must genuinely be cut to match the rendered
slice.

**Verified.** Full render now reproduces the source's stream structure exactly:

| | source | output |
|---|---|---|
| video stream | 26.067s | 26.068s |
| audio stream | 26.122s | 26.122s |
| container | 26.122s | **26.122s** |

versus 26.067s from the old `-shortest` workaround. Both branches are locked in
by unit test. See [logic.md D30](logic.md#d30).


---

### BUG-10 — rendering in place destroyed the source video *(Phase 6, data loss)*

**Found:** deliberately probing destructive edge cases before declaring Phase 5
done.

**Problem.** FFmpeg reads the source (for its audio) while writing the output. If
`-o` pointed at the input, it truncated the file as it went. Measured: a 5.000s
source became a **corrupted 0.433s fragment**. The post-render verification did
catch the broken output — but only after the input was already gone.

This was the most serious defect in the project: silent, irreversible, and
triggered by a plausible typo.

**Fix.** Compare `os.path.realpath` of input and output before anything is
opened, and refuse. Verified: the guard fires and the source is left byte-identical.

---

### BUG-11 — the video capture leaked if renderer construction failed *(Phase 6, minor)*

**Problem.** `render()` opened a `ReframingPipeline` (which holds a
`cv2.VideoCapture`), then constructed the renderer. The `try/finally` that closes
the pipeline began *after* that, so anything raising in between leaked the handle.

**Fix.** The pipeline is opened in a `with` block from the start; it already had
`__enter__`/`__exit__`.

---

### BUG-12 — audio desync on a millisecond-timebase source *(Phase 6, correctness)*

**Found:** the long-form drift test — a full render of the 59.94fps clip — where
the output's *video stream* was 70.287s against the source's 70.817s, despite
every frame being present.

**Diagnosis.** Not a dropped frame: ffprobe, OpenCV metadata, OpenCV reads and
frames rendered all agreed at **4213**. The cause was the source's timebase.
Inspecting its packet timestamps:

| frame interval | count |
|---|---|
| 0.017s | 3407 |
| 0.016s | 804 |
| 0.018s | 1 |

The container stores timestamps in **milliseconds**, which cannot represent a
16.683ms frame interval, so frames alternate 16/17ms. Across 4213 frames that
quantization accumulates: the source's real timeline is 70.801s, not the 70.287s
implied by 60000/1001.

Rendering at the nominal rate therefore produced video **0.53s shorter than the
source's own timeline** while the audio was copied at full length — so the two
progressively separated, ending ~0.5s apart. Well past the ~100ms at which lip
sync is visibly wrong.

**Fix.** Prefer `avg_frame_rate` (frames ÷ duration) when it differs from
`r_frame_rate` by more than 0.2%; otherwise keep the nominal rate. The average
reproduces the source's own timeline by construction. The tolerance stops
ordinary rounding noise — the 24fps and 30fps clips differ in the fifth decimal —
from switching rates pointlessly.

Only 1 of 21 dataset videos is affected, but for that one the result was
visible desync. See [logic.md D33](logic.md#d33).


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

### 5. Phase 4 unit tests — `test_phase4_units.py`

**15/15 passing.** Two are invariants swept across seven frame shapes (720p,
1080p, 4K, 2.35:1, 2.40:1, square, portrait) x both zoom modes x absurd centres
and target sizes:

- **every window is exactly 9:16** — worst deviation `0.00e+00`
- **every window stays entirely inside the frame** — 0 violations
- the integer window is still in bounds *after rounding* (the renderer slices
  with those integers, so float-only correctness is not enough)

Clamping:
- pins to x=0 at the left edge and to the right boundary at the right edge
- a centred subject is **not** flagged as clamped (the regression test for BUG-6)
- clamping moves the target without resizing it
- **clamping is idempotent** — three successive clamps drift `0.00e+00` px, which
  is what lets a settled edge target stop moving instead of creeping

Fit and zoom:
- an oversized target is flagged, not silently mis-framed, and still centred on
- zoom respects `CROP_MIN_HEIGHT_FRACTION` on a tiny face box
- a wider target produces a *taller* window (fixed aspect ratio)
- a source already at 9:16 uses the whole frame; one narrower than 9:16 is
  width-limited

### 6. Phase 4 on real footage — `test_cropping.py`

Invariants held on **every frame of every video tested** — no aspect deviation,
no out-of-bounds window, no wrong-sized slice.

**Subject containment** — the metric that matters, since every other number can
look healthy while the crop frames empty space:

| video | subject centre inside | subject fully inside |
|---|---|---|
| `2FgBOgck_K0` interview | **99.7%** | 93.6% |
| `lRrkaLTVHrs` diver+octopus | **99.5%** | 53.6% |
| `W23wqmMco6E` person+dog (cluster) | **100.0%** | 79.5% |
| `kPjiX5mu_aM` 4K kite (motion-driven) | **98.6%** | 78.7% |
| `vF2mmOwXTgE` 59.94 fps | **99.5%** | 94.4% |

"Fully inside" is legitimately lower: a wide body box or a merged cluster region
cannot fit a window that is 31.6% of the frame width, so the crop centres on it
and crops through by design ([logic.md D27](logic.md)).

**Framing and motion**, interview clip, zoom off:

| metric | value |
|---|---|
| window | 405px fixed (31.6% of frame width) |
| pinned to an edge | 0% (subject stays mid-frame) |
| eased step per frame | mean 3.12px (0.24% of width), max 29.3px |
| pan speed limit | 32.03px/frame — respected |
| frames fully still | **41%** |
| hard cuts | 1, 84.3px (the one hysteresis-confirmed switch) |

**Cluster mode**, person+dog: 25.1% of frames have a merged region wider than the
window (handled by centring), 65% of frames fully still.

**Zoom comparison**, same clip: window drops 405px -> 243px, giving noticeably
tighter Opus-style framing and visibly softer output (243px upscaled to a 720px
preview). This is the tradeoff behind the default in
[logic.md D26](logic.md).

**Edge clamping**, `synthetic_edges.mp4`: 44% of frames pinned to a side edge,
post-smoothing rescue clamp **0.0%** — the pre-smoothing clamp absorbs all of it.

### 7. Portrait previews

`--preview` renders the actual cropped 9:16 video (720x1280, silent). Visual
check on the interview clip confirms the subject is correctly framed across
three different camera setups within the clip.


### 4. Robustness sweep — `sweep_datasets.py`

See [Sweep results](#sweep-results) below.

---

### 8. Phase 5 unit tests — `test_phase5_units.py`

**17/17 passing.** These test the FFmpeg command the renderer *builds*, without
encoding — a render takes minutes, so encoding-based testing cannot cover the
branches that actually differ.

**Frame rate integrity** (the drift guard)
- the exact rational reaches FFmpeg for both input and output, across all five
  rates in the dataset (24000/1001, 30000/1001, 60000/1001, 25/1, 24/1)
- no decimal frame rate leaks into the command anywhere

**Audio handling**
- AAC is copied bit-exact; Opus/Vorbis/PCM are re-encoded to AAC
- a source with no audio produces no audio mapping (no invented empty stream)
- `--no-audio` does not even open the source as a second input

**Truncation guard** — the BUG-9 regression tests
- a full render does **not** pass `-shortest`
- a partial render **does**

**Codec, container, sizing**
- H.264 / yuv420p / `+faststart`
- raw input declared `bgr24` (OpenCV's order — `rgb24` would swap red and blue)
- odd output dimensions rejected at construction, not 200 frames into an encode
- output geometry is identical regardless of crop window size
- resize is a no-op when already at the target size

### 9. End-to-end renders

| case | result |
|---|---|
| interview, full render | 625 frames, 1080×1920, audio copied, **duration 26.122s = source exactly** |
| synthetic (no audio track) | 150 frames, renders clean, correctly reports no audio |
| person+dog, `--max-seconds 6 --mode cluster` | video 6.000s, audio trimmed to 5.991s |

Every render passes its own verification: H.264/yuv420p, dimensions, frame rate
matching the source, frame count matching frames written, audio present.

Visual check of the finished 1080×1920 file confirms the subject is correctly
framed across all three camera setups within the interview clip.

**Speed:** ~4.4 fps encode throughput, about 5.5× slower than realtime — the
same as the analysis passes, because detection dominates and encoding is nearly
free by comparison.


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
| Crop window is always exactly 9:16 | Unit-swept over 7 frame shapes; checked on every frame of every real video |
| Crop window never leaves the frame | Same, including after integer rounding |
| The crop actually frames the subject | 98.6-100% subject-centre containment on 5 real videos |
| Edge clamping settles instead of vibrating | Idempotent by unit test; 44% pinned with 0% post-smoothing rescue |
| Per-frame smoothing replaces interpolation | Continuous path with no lookahead; fps-independence unit-tested |
| Output carries the original audio | Copied bit-exact from AAC; verified present on every render |
| No audio/video drift | Exact rational frame rate, unit-tested on 5 rates and re-verified on each output |
| Output duration matches the source | 26.122s vs 26.122s on a full render (BUG-9) |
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
8. **A subject can outrun the crop.** `MAX_PAN_SPEED_FRACTION_PER_SEC = 0.6`
   caps lateral tracking at 60% of frame width per second; a faster subject
   escapes the window. Quantified rather than assumed: all real dataset footage
   tested stays within it (98.6–100% subject-centre containment), but the
   deliberately extreme synthetic sweep at ~73% width/sec drops containment to
   54%. No change made, because the data does not justify one on this dataset.
   If it ever bites, the principled fix is escape-aware panning — relax the
   speed limit as the subject nears the window edge, the way an operator hurries
   when a subject is about to leave frame — rather than simply raising the cap,
   which would reintroduce whip-pans everywhere.
9. **Vertical framing is inherited from the source** when zoom is off, since the
   window is full frame height. Unavoidable for 16:9 -> 9:16 without zooming.

---

## Next steps — Phase 6 (polish and packaging)

The pipeline is end-to-end complete. What remains is refinement:

1. **Batch processing.** `render.py` handles one file; a folder-level command
   would make producing a full sample set practical.
2. **Threshold tuning across the dataset.** `CLUSTER_MIN_SCORE_RATIO` and
   `CLUSTER_MAX_REGION_FRACTION` are still hand-set — only the cluster *distance*
   was derived from measurement. Same for `SCORE_WEIGHTS`.
3. **Look at `ejx06woQGA0`**, the weakest sweep result (2 switches, 0.218
   stabilisation) — 2.35:1 ultrawide and motion-fallback driven.
4. **Shot-boundary detection.** Currently handled indirectly via the
   lost-subject grace period, which costs up to 600ms of holding a stale target
   at a hard cut.
5. **Performance.** ~5.5× slower than realtime, dominated by per-frame
   detection. Batching YOLO inference or a lighter detection cadence for the
   *scoring* path (tracking still needs every frame) are the obvious levers.
6. **Packaging.** A venv for reproducibility, `.gitignore` for `__pycache__`,
   and the repo-root fix noted below.

### Repo hygiene, outstanding

- `.git` is initialised in `src/`, not the project root, so `data/`, `output/`
  and the root-level docs are untracked. This already caused one incident: the
  tracked copies of the docs went stale while the authored copies sat outside
  the repo. Docs are currently duplicated into `src/` as a workaround.
- `__pycache__/*.pyc` files are tracked and should be gitignored.
- A merge with `origin/main` (unrelated histories) was resolved in favour of the
  current work and is staged but **not committed**.
