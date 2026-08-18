# HANDOVER — Content-Aware Video Reframing

Complete handover for the project: what it does, how it works, why every
significant decision was made, what is finished, what is not, and how to finish
it.

**Status: all six phases complete.** The system takes a landscape video and
produces a 9:16 portrait video that follows the important subject, with the
original audio preserved.

```bash
cd video_cropper/src
python render.py ../data/Dataset1/2FgBOgck_K0.mp4 -o ../output/final.mp4
```

| Document | Purpose |
|---|---|
| **HANDOVER.md** (this file) | Everything, in one place |
| [RUNNING.md](RUNNING.md) | Command-by-command run guide |
| [workflow.md](workflow.md) | How the system works, stage by stage |
| [logic.md](logic.md) | Why each decision was made (D1–D34) |
| [workdone.md](workdone.md) | Status, bug reports, full test results |

---

## 1. What the project does

Input: a landscape video, single- or multi-subject, any resolution or frame rate.
Output: a 9:16 portrait video where the crop follows the most important subject,
moves smoothly, and keeps the original audio.

Inspired by Opus Pro / AI Reframe. **This is not a reimplementation of their
system** — it is an independent, explainable pipeline built from open-source
components, where every decision can be inspected and tuned.

### Design goals, and how they were met

| Goal | How |
|---|---|
| Follow the important subject | 5-component interest score over detected + motion candidates |
| Work across varied content | Class-agnostic scoring, motion fallback, no per-video special cases |
| Handle multiple subjects | Hysteresis for choosing between them; cluster mode for framing them together |
| Smooth, stable movement | Dead zone + EMA + pan-speed limit, all time-parameterised |
| Preserve audio | FFmpeg mux, copied bit-exact |

---

## 2. The pipeline

```
INPUT VIDEO (landscape, any resolution / fps)
        |
  === EVERY FRAME ===
        |
  Downscale for detection (<=960px)
  YOLOv8n + ByteTrack  ->  boxes + track IDs
  Face refinement inside "person" boxes
  Motion-saliency fallback (when YOLO confidence is weak)
        |                                    -> List[CandidateRegion]
  Interest scoring (5 weighted components)
        |                                    -> List[ScoredRegion], ranked
        |
  === EVERY ~200ms (crop decisions) ===
        |
  Subject re-identification + hysteresis
  Cluster merging (optional mode)
        |                                    -> SelectionResult
        |
  === EVERY FRAME AGAIN ===
        |
  Clamp target so a 9:16 window fits
  Temporal smoothing (one frame's worth)
  Build the 9:16 crop window
  Cut, resize, pipe raw BGR24 to FFmpeg
        |
  === ONE PASS ===
        |
  H.264 encode + original audio muxed in
  Verify the written file against the source
        |
OUTPUT (9:16 portrait, audio preserved)
```

### The single most important structural idea

**Detection and tracking run on every frame. Crop *decisions* run on a time
interval. Smoothing runs on every frame again.**

- Tracking is *sequential* — ByteTrack associates boxes assuming small
  frame-to-frame movement. Feed it every 5th frame and subjects appear to
  teleport, association fails, and track IDs churn. Everything downstream that
  depends on identity then breaks.
- Crop decisions have no such constraint. A camera operator does not re-aim 60
  times a second.
- Smoothing runs per-frame because that *is* the interpolation between decisions
  — with no lookahead and no seams.

---

## 3. Module map

| Module | Phase | Responsibility |
|---|---|---|
| `config.py` | all | Every tunable parameter, reasoning inline |
| `geometry.py` | all | Pure bbox maths — area, centre, IOU, union, distance |
| `video_utils.py` | all | fps-aware helpers (`ms_to_frames`) |
| `detection.py` | 2 | YOLO + ByteTrack + face refinement + motion fallback |
| `scoring.py` | 2 | `InterestScorer` — ranks candidates |
| `subject_selector.py` | 3 | Stable subject choice over time |
| `smoothing.py` | 3 | Camera-like movement |
| `cropping.py` | 4 | 9:16 window sizing and clamping |
| `pipeline.py` | 4 | `ReframingPipeline` — a window per frame |
| `renderer.py` | 5 | FFmpeg encode + audio mux |
| `render.py` | 5 | **End-to-end CLI** |
| `batch.py` | 6 | Folder-level rendering |

Test and tooling: `test_phase3_units.py` (24), `test_phase4_units.py` (15),
`test_phase5_units.py` (20), `test_cropping.py`, `test_selection.py`,
`sweep_datasets.py`, `test_pipeline.py`, `generate_test_video.py`.

Data flows through five small dataclasses:

```
CandidateRegion -> ScoredRegion -> SelectionResult -> SmoothedTarget -> CropWindow
"detected here"   "this useful"    "frame this"       "camera is here"  "cut these pixels"
```

---

## 4. Why it is built this way

Full rationale is in [logic.md](logic.md) (D1–D34). The decisions that matter
most:

### Class-agnostic scoring — the most valuable property in the system

YOLO's class label is recorded for debugging and **never used for ranking**.

This was validated the hard way. On the Dataset 2 underwater clip, YOLO labelled
the same octopus a *motorcycle*, a *teddy bear* and a *dog* across nearby frames.
Any class-weighted importance scheme would have produced wildly different scores
for an unchanging subject. Because selection depends only on confidence, size,
centrality, motion and persistence, the crop stayed locked on the right region.

Measured: **23 distinct source/class/ID labels, only 2 subject switches** across
35 seconds.

### Everything is time-based, never frame-based

The datasets span 23.98, 24, 25, 29.97 and 59.94 fps. "Every 5 frames" means
208ms at 24fps and 167ms at 30fps — different behaviour per video for no
principled reason. So sampling intervals, hysteresis duration, grace periods,
smoothing time constants and motion normalisation are all expressed in real time
and converted per video.

### Hysteresis, because scores are close

On the Dataset 1 interview the top two candidates sat **0.03 apart**. Frame noise
alone flips that ordering. A challenger must beat the incumbent by 0.15 **and**
hold the lead for 500ms continuously before the crop switches.

### The clamp runs before smoothing, not after

Clamping the finished window makes the smoother and the clamp fight at frame
edges — the window vibrates instead of settling, and the smoother's state drifts
away from where the camera actually is. Clamping the *target* first means the
smoother only ever chases reachable positions.

Measured: 44% of frames pinned against an edge, post-smoothing rescue clamp
firing on **0%**.

### FFmpeg for output, not OpenCV

`cv2.VideoWriter` cannot carry an audio stream at all — it would silently produce
a mute file. FFmpeg also gives H.264 in yuv420p and `+faststart`, which is what
makes a file play everywhere.

---

## 5. What was found by measuring rather than assuming

Twelve defects were found and fixed. Several were only visible because a metric
was checked instead of trusted — these are the ones worth knowing about.

| Bug | What it was | Impact |
|---|---|---|
| **BUG-10** | `-o` pointing at the input **destroyed the source file** | 5.0s source → corrupted 0.43s fragment |
| **BUG-12** | Rendering at nominal frame rate desynced a ms-timebase source | ~0.5s audio drift by end of clip |
| **BUG-9** | `-shortest` truncated audio that was legitimately longer than video | 55ms of real audio discarded |
| **BUG-1** | Optical flow ran at full resolution | 58× slower than needed on 4K |
| **BUG-2** | Motion score was resolution/scale/fps dependent | up to 4× underestimation |
| **BUG-7** | Clamping metric measured the wrong clamp | reported 0% on a clip clamped 44% of the time |

Three of these deserve a note, because the *first* explanation was wrong in each
case:

**BUG-2 was self-inflicted.** Fixing BUG-1 (running optical flow downscaled) was
correct for speed, but I claimed it cost no accuracy. Checking that claim showed
it was false: Farneback reports displacement in pixels *of the image it was
given*, so downscaling 1920→480 shrinks every magnitude 4×. The fixed `/15.0`
divisor then underestimated motion badly. The real fix was to normalise as
*fraction of frame width per second*, which is resolution-, scale- and
fps-independent. Verified: identical content at 720p, 1080p and 4K now scores
within 0.0002.

**BUG-9 and BUG-12 both looked like dropped frames.** Both were investigated by
assuming OpenCV had lost frames. In both cases it had not — ffprobe, OpenCV
metadata and actual reads all agreed exactly. BUG-9 was the source's audio
genuinely running past its last video frame; BUG-12 was millisecond timestamp
quantization accumulating across 4213 frames. Neither would have been found
without comparing stream-level durations against frame counts.

**BUG-7 is the cautionary one.** The clamping metric read the post-smoothing
flags, which by design almost never fire. It reported **0% clamping on a clip
whose subject is pinned to an edge 44% of the time** — and would have supported
the confident, wrong conclusion that edge clamping never happens and needed no
validation.

---

## 6. What is done, and how well it works

### Test coverage

| Suite | Count | What it covers |
|---|---|---|
| `test_phase3_units.py` | 24 | Hysteresis, subject continuity, clustering, smoothing |
| `test_phase4_units.py` | 15 | Crop geometry invariants, edge clamping, zoom |
| `test_phase5_units.py` | 20 | Frame rate integrity, audio handling, codec settings |
| **Total** | **59** | All passing |

Plus real-footage harnesses (`test_cropping.py`, `test_selection.py`) and a
21-video robustness sweep.

### Results on real footage

**Subject containment** — does the crop actually frame the subject:

| video | centre inside |
|---|---|
| interview | 99.7% |
| diver + octopus | 99.5% |
| person + dog (cluster) | 100.0% |
| 4K kite (motion-driven) | 98.6% |
| 59.94 fps | 99.5% |

**Robustness sweep** — 8s of all 21 videos: **every video processed without
error**. 11 had zero subject switches; 9 more had exactly one. Stabilisation
ratio 0.218–0.684, so smoothing engages on every video. Formats covered 720p→4K,
23.98→59.94fps, 16:9→2.40:1 ultrawide.

**Rendering** — verified on every render: H.264/yuv420p, exact dimensions, frame
rate matching source, frame count matching frames written, audio present,
duration matching source (26.122s vs 26.122s on a full render).

### Known limitations

1. **A fast subject can outrun the crop.** The pan speed limit caps tracking at
   60% of frame width per second. All real dataset footage stays within it
   (98.6–100% containment); a deliberately extreme synthetic sweep at ~73%/sec
   drops to 54%. Quantified, not fixed — the data did not justify it.
2. **Haar face detection is frontal-only.** Profile views fall back to the person
   box. Degrades gracefully.
3. **No shot-boundary detection.** Hard cuts are handled indirectly via the
   lost-subject grace period, costing up to 600ms holding a stale target.
4. **Vertical framing is inherited from the source** when zoom is off, since the
   window is full frame height. Unavoidable for 16:9→9:16 without zooming.
5. **Spatial matching could in principle drift between subjects** if the followed
   subject vanishes and another sits within 0.20 of the frame diagonal. Not
   observed in practice.
6. **Performance:** ~5.5× slower than realtime, dominated by per-frame detection.
7. **Cluster sub-thresholds are hand-set.** Only the cluster *distance* was
   derived from measurement; `CLUSTER_MIN_SCORE_RATIO`,
   `CLUSTER_MAX_REGION_FRACTION` and `SCORE_WEIGHTS` were reasoned about but not
   tuned against data.

---

## 7. What remains, and how to do it

Nothing is blocking — the pipeline is complete and produces finished output. What
follows is improvement work, in the order I would tackle it.

### 7.1 Tune the remaining thresholds against data *(highest value)*

`SCORE_WEIGHTS`, `CLUSTER_MIN_SCORE_RATIO` and `CLUSTER_MAX_REGION_FRACTION` are
the last hand-set numbers.

**How:** the method that worked for `CLUSTER_DISTANCE_THRESHOLD` — instrument the
decision, run it over the dataset, and look at the distribution of what is being
accepted and rejected. That is how the 0.15 threshold was found to be rejecting
75% of neighbours on distance alone. Use `subject centre inside` and `switches
per minute` from `test_cropping.py` as the objective; do not tune by eye.

### 7.2 Investigate `ejx06woQGA0` *(concrete, bounded)*

The weakest sweep result: 2 switches in 8s and the lowest stabilisation ratio
(0.218). It is 2.35:1 ultrawide *and* motion-fallback driven.

**How:** `python test_cropping.py ../data/Dataset1/ejx06woQGA0.mp4 --max-seconds 20
--debug-video ../output/ejx.mp4` and watch what the selector is doing at each
switch. Likely either the motion fallback producing unstable blobs, or the
ultrawide geometry interacting badly with the hysteresis margin.

### 7.3 Shot-boundary detection

Currently a hard cut in the source is handled *indirectly*: the subject
disappears, grace expires after 600ms, the system cuts. It works but holds a
stale target for up to 600ms.

**How:** a cheap histogram-difference check per frame. On a detected cut, reset
the selector's state (clear the primary, clear the challenger, force a cut in the
smoother) instead of waiting out the grace period. Keep it behind a config flag
and measure switches-per-minute before and after — a too-sensitive detector will
make things worse, not better.

### 7.4 Performance

~5.5× slower than realtime, dominated by per-frame YOLO.

**How, in order of payoff:** batch YOLO inference across several frames; lower
`DETECTION_MAX_WIDTH` (960 is conservative); consider running *scoring* less
often than detection — tracking genuinely needs every frame, but the optical flow
that feeds `motion_magnitude` may not. Measure with `test_cropping.py` before and
after; do not trade containment for speed.

### 7.5 Repo layout *(do this before collaborating)*

`.git` is initialised in `src/`, not the project root, so `data/`, `output/` and
the root-level docs are outside version control. This has already caused one
incident: the tracked copies of the docs went stale while the authored copies sat
outside the repo, so a commit would have captured working code with outdated
documentation. Docs are currently duplicated into `src/` as a workaround.

**How:** `git init` at `video_cropper/`, move the history or start fresh, delete
the duplicated docs in `src/`. Twenty minutes, and it removes a whole class of
confusion.

---

## 8. Tuning reference

Everything adjustable is in [config.py](src/config.py) with reasoning inline.

| Setting | Default | Effect |
|---|---|---|
| `CROP_MODE` | `dominant` | `cluster` frames interacting subjects together |
| `CROP_ZOOM_ENABLED` | `False` | `True` = tighter framing, softer image |
| `HYSTERESIS_SCORE_MARGIN` | `0.15` | Higher = harder to switch subject |
| `HYSTERESIS_DURATION_MS` | `500` | How long a lead must hold |
| `SUBJECT_LOST_GRACE_MS` | `600` | How long to hold a vanished subject |
| `SMOOTHING_POSITION_TIME_CONSTANT_MS` | `350` | Higher = lazier camera |
| `SMOOTHING_DEADZONE_FRACTION` | `0.012` | Higher = holds still through more jitter |
| `MAX_PAN_SPEED_FRACTION_PER_SEC` | `0.6` | Higher = chases faster subjects |
| `OUTPUT_HEIGHT` | `1920` | Output size; width follows 9:16 |
| `H264_CRF` | `20` | Lower = better quality, bigger file |

**Do not upgrade OpenCV to 5.x** — `CascadeClassifier`, used for face-priority
framing, broke in 5.0.0. The pin in `requirements.txt` is deliberate.

---

## 9. Working principles that paid off

Carried from the original handover, and each earned its place:

1. **Validate every phase before starting the next.** Phases 3, 4 and 5 each
   surfaced defects in the phase before.
2. **Test on real footage, not just synthetic.** The octopus mislabelling, the
   0.03 score gap and the millisecond timebase were all real-data findings.
3. **But keep synthetic clips for what real data lacks.** No dataset video puts a
   subject against the frame edge, so edge clamping had no real-video coverage
   until a clip was generated for it — and that clip immediately exposed BUG-7.
4. **Prefer configurable behaviour to hard-coded special cases.**
5. **Derive thresholds instead of guessing.** The cluster distance went from a
   guessed 0.15 to a value derived from what fits in a portrait crop, and merging
   went from 3% to 79% of decisions.
6. **Check your own claims.** BUG-2 existed because "downscaling costs no
   accuracy" sounded obviously true. It was not.
7. **Make metrics measure the thing you care about.** BUG-7 reported 0% on a clip
   that was clamped 44% of the time.

---

## 10. Quick reference

```bash
cd video_cropper/src
```

| Goal | Command |
|---|---|
| Verify install | `python test_phase3_units.py && python test_phase4_units.py && python test_phase5_units.py` |
| **Render one video** | `python render.py <input> -o ../output/out.mp4` |
| **Render a folder** | `python batch.py ../data/Dataset1 -o ../output/d1` |
| Multi-subject scenes | add `--mode cluster` |
| Tighter framing | add `--zoom` |
| Inspect decisions | `python test_cropping.py <input> --debug-video ../output/dbg.mp4` |
| Dataset health check | `python sweep_datasets.py --seconds 8 --mode cluster` |

Full usage: [RUNNING.md](RUNNING.md).
