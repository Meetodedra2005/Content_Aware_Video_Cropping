

# workflow.md — How the system works, end to end

This document answers one question: **what happens from the moment a video
enters the system until a portrait video comes out?**

For *why* each decision was made, see [logic.md](logic.md). For current status
and test results, see [workdone.md](workdone.md).

---

## 1. The pipeline at a glance

```
                     INPUT VIDEO (landscape, any resolution / fps)
                                    |
   ============================ EVERY FRAME ============================
                                    |
                    [1] Frame read (OpenCV VideoCapture)
                                    |
                    [2] Downscale copy for detection (<= 960px wide)
                                    |
                    [3] YOLOv8n + ByteTrack  -->  boxes + track IDs
                                    |
                    [4] Face refinement inside "person" boxes
                                    |
                    [5] Motion-saliency fallback (if YOLO confidence weak)
                                    |
                          -> List[CandidateRegion]
                                    |
                    [6] Interest scoring (5 weighted components)
                                    |
                          -> List[ScoredRegion], ranked
                                    |
   ========================= EVERY ~200 ms ============================
                                    |
                    [7] Subject selection + hysteresis
                                    |
                    [8] Cluster merging (optional mode)
                                    |
                          -> SelectionResult (target region)
                                    |
                    [9] Temporal smoothing (EMA + dead zone + speed clamp)
                                    |
                          -> SmoothedTarget (crop centre + size)
                                    |
   ============================ PHASE 4/5 =============================
                                    |
                    [10] 9:16 crop window + boundary clamping     [PHASE 4]
                    [11] Per-frame coordinate interpolation       [PHASE 4]
                    [12] Crop + resize every frame                [PHASE 5]
                    [13] FFmpeg encode + original audio mux       [PHASE 5]
                                    |
                     OUTPUT VIDEO (9:16 portrait, audio preserved)
```

**The two-rate structure is the single most important thing about this
pipeline.** Detection, tracking and scoring run on *every* frame. Crop
decisions run on a *time-based* interval (~200 ms). Steps 1–6 are per-frame;
steps 7–9 are per-decision. See [logic.md](logic.md#d3) for why.

---

## 2. Module map

| Module                     | Phase       | Responsibility                                         |
| -------------------------- | ----------- | ------------------------------------------------------ |
| `config.py`              | all         | Every tunable parameter, with the reasoning inline     |
| `geometry.py`            | all         | Pure bbox maths — area, centre, IOU, union, distance  |
| `video_utils.py`         | all         | fps-aware helpers (`ms_to_frames`)                   |
| `detection.py`           | 2           | YOLO + ByteTrack + face refinement + motion fallback   |
| `scoring.py`             | 2           | `InterestScorer` — ranks candidates by interest     |
| `subject_selector.py`    | **3** | `SubjectSelector` — stable subject choice over time |
| `smoothing.py`           | **3** | `CropTargetSmoother` — camera-like movement         |
| `test_pipeline.py`       | 2           | Phase 2 smoke test (detection + scoring only)          |
| `test_phase3_units.py`   | **3** | Deterministic unit tests for the Phase 3 logic         |
| `test_selection.py`      | **3** | Phase 3 validation on real video + debug overlay       |
| `sweep_datasets.py`      | **3** | Robustness sweep across all dataset videos             |
| `generate_test_video.py` | 1           | Synthetic clip for smoke testing                       |

Data flows through three small dataclasses:

```
CandidateRegion  (detection.py)   bbox, confidence, source, class_name, track_id
      |                            "something was detected here"
      v
ScoredRegion     (scoring.py)     candidate, score, breakdown
      |                            "and this is how interesting it is"
      v
SelectionResult  (subject_selector.py)  target_bbox, primary, members, switched, reason
      |                            "and this is what we are going to frame"
      v
SmoothedTarget   (smoothing.py)   center_x, center_y, width, height, cut
                                   "and this is where the camera actually is"
```

---

## 3. What happens to a single frame

### Step 1 — Read

`cv2.VideoCapture` yields a BGR frame at native resolution. Frame rate is read
once per video (`video_utils.get_video_fps`) and every time-based config value
is converted into a frame count for *that* video.

### Step 2 — Downscale for detection

If the frame is wider than `DETECTION_MAX_WIDTH` (960), a resized copy is made.
Detection runs on the copy; **every resulting bbox is scaled back to full
resolution before leaving `detection.py`**, so everything downstream works in
original-resolution coordinates.

### Step 3 — Detect and track

`YOLO.track(..., persist=True, tracker="bytetrack.yaml")` runs on the
downscaled frame. YOLO gives boxes, classes, confidences; ByteTrack attaches a
`track_id` that persists across frames.

### Step 4 — Face refinement

For each `person` box, a Haar cascade searches inside it. If a face is found,
the candidate's bbox is **replaced** by the tighter face box and its `source`
becomes `"face"`. This runs on the full-resolution frame.

### Step 5 — Motion fallback

If the best YOLO confidence this frame is below
`DETECTION_CONFIDENCE_FALLBACK_THRESHOLD`, frame differencing produces extra
candidates with `source="motion"`, `confidence=0.0` and `track_id=None`. These
are *added* to the YOLO candidates, not substituted.

### Step 6 — Score

`InterestScorer.score_candidates()` computes five normalised components and
combines them with the weights in `SCORE_WEIGHTS`:

```
interest_score =  0.25 * confidence          (detector certainty)
                + 0.20 * relative_size       (bbox area / frame area)
                + 0.20 * centrality          (closeness to frame centre)
                + 0.20 * motion_magnitude    (optical flow in the region)
                + 0.15 * track_persistence   (how long it has been tracked)
```

Two components carry per-frame state, which is why scoring must also run every
frame:

- **motion_magnitude** — dense Farneback optical flow between consecutive
  frames, computed on a copy no wider than `FLOW_MAX_WIDTH` (480), then
  normalised into *fraction of frame width per second* so the value means the
  same thing at any resolution or frame rate.
- **track_persistence** — a per-`track_id` counter, saturating at
  `PERSISTENCE_SATURATION_MS` of continuous tracking, decaying by 2 per frame
  when unseen, and **reset when a track ID reappears far from where it was
  last seen** (the ByteTrack ID-reuse safeguard).

The output is sorted highest-score-first. Notably, **the class name is never
used for selection** — see [logic.md](logic.md#d8).

---

## 4. What happens at a crop decision (Phase 3)

Every `FRAME_SAMPLE_INTERVAL_MS`, the ranked list goes to `SubjectSelector`.

### Step 7a — Re-identify the subject we are already following

The selector holds `_PrimaryState` (track_id + last bbox + score). To apply
hysteresis it must first answer *"is our subject in this frame?"*, using a
three-tier match:

1. **Same `track_id` AND still spatially plausible** (centre moved less than
   `SUBJECT_MATCH_DISTANCE_THRESHOLD` of the frame diagonal).
2. Otherwise **strongest bbox overlap** above `SUBJECT_MATCH_IOU_THRESHOLD` —
   catches ID changes after occlusion, and motion blobs that have no ID at all.
3. Otherwise **nearest centre** within the distance threshold — catches fast
   movers whose boxes no longer overlap between decisions.

A track ID that reappears far away fails tier 1 *by design* and is not treated
as our subject.

### Step 7b — Decide

| Situation                                                                 | Action                               |
| ------------------------------------------------------------------------- | ------------------------------------ |
| No subject yet                                                            | Adopt the top candidate (bootstrap)  |
| Our subject is still ranked first                                         | Hold. Clear any challenger           |
| Another candidate leads by**< `HYSTERESIS_SCORE_MARGIN`**         | Hold. Clear challenger               |
| Another leads by ≥ margin, but for**< `HYSTERESIS_DURATION_MS`** | Hold. Accumulate challenger time     |
| Another leads by ≥ margin for ≥ duration                                | **Switch**                     |
| Our subject is missing,**< `SUBJECT_LOST_GRACE_MS`**              | Hold the previous target unchanged   |
| Our subject is missing, ≥ grace                                          | **Switch** to the current best |
| No candidates at all                                                      | Re-emit the previous target          |

A challenger that loses its lead for even one decision has its clock reset — a
lead must be *continuous*, not cumulative.

### Step 8 — Cluster merging (when `CROP_MODE == "cluster"`)

Starting from the primary's bbox, absorb any candidate that is:

- scoring at least `CLUSTER_MIN_SCORE_RATIO` of the primary's score, **and**
- within the per-video merge distance of the *current region* (not just the
  primary — merging is transitive, so child → ball → dog all merge). That
  distance is derived from `CLUSTER_DISTANCE_FRACTION_OF_CROP` and the frame's
  own shape, so it adapts to ultrawide sources, **and**
- would not push the merged region past `CLUSTER_MAX_REGION_FRACTION` of the
  frame area.

Repeat until nothing more can be absorbed. In `"dominant"` mode this step is
skipped entirely and the target is the primary's bbox alone.

### Step 9 — Smooth

`CropTargetSmoother.update()` applies three mechanisms in order:

1. **Dead zone** — if the target moved less than
   `SMOOTHING_DEADZONE_FRACTION` of frame width/height, the crop does not move
   at all. This is what distinguishes "the subject is standing still" from "the
   subject is slowly walking".
2. **EMA** — `alpha = 1 - exp(-dt / tau)`, with separate time constants for
   position (`350 ms`) and size (`900 ms`, deliberately lazier — zoom reads as
   more intrusive than pan). Deriving alpha from elapsed time makes smoothing
   identical at any frame rate.
3. **Pan speed clamp** — movement is capped at
   `MAX_PAN_SPEED_FRACTION_PER_SEC × frame_width × dt`, so a large target jump
   cannot produce a whip-pan.

When the selector reports `switched=True` and `SUBJECT_SWITCH_BEHAVIOR="cut"`,
all three are bypassed and the crop snaps to the new subject — a deliberate
cut, which reads as an editorial decision rather than a lost track.

---

## 5. Steps 10–13 — not yet built

- **Phase 4 (cropping):** convert `SmoothedTarget` into a 9:16 window, size it
  to contain the target region, clamp it to frame boundaries (with the caveat
  that clamping near an edge must not re-introduce jitter), and interpolate
  crop coordinates for the frames *between* decision points.
- **Phase 5 (rendering):** crop and resize every frame, encode with FFmpeg, and
  mux the original audio stream through untouched.

---

## 6. Running it

All commands run from inside `src/`.

Phase 3 unit tests — fast, no video required:

```bash
python test_phase3_units.py
```

Phase 3 on a real video, with per-decision log:

```bash
python test_selection.py ../data/Dataset1/2FgBOgck_K0.mp4
```

Summary metrics only, with an annotated debug video for visual checking:

```bash
python test_selection.py ../data/Dataset2/lRrkaLTVHrs.mp4 --quiet --mode cluster --debug-video ../output/debug.mp4
```

Robustness sweep across every dataset video:

```bash
python sweep_datasets.py --seconds 8 --mode cluster
```

In the debug overlay: grey = all candidates, yellow = cluster members,
green = primary subject, blue = smoothed crop target, red dot = raw target
centre, green dot = smoothed centre.
