# logic.md — Why every important decision was made

Each entry follows: **Problem → Options → Chosen → Reason → Rejected because**.

For *how* the system works, see [workflow.md](workflow.md). For status and test
results, see [workdone.md](workdone.md).

Decisions marked **[P3]**–**[P6]** were made or revised during the correspondingly numbered phase.

---

## Detection and tracking

### D1. Why YOLOv8n?

**Problem.** We need to find candidate subjects in arbitrary landscape footage.

**Options.** Classical detectors (HOG, Haar); YOLOv8 n/s/m/l/x; DETR or another
transformer detector; a saliency model with no object notion.

**Chosen.** YOLOv8n (nano) pretrained on COCO.

**Reason.** COCO's 80 classes already cover the overwhelming majority of what
the datasets contain — people, cars, animals, aircraft. The nano variant runs
fast enough to process every frame, which the tracker requires (see D3), and
detection quality is not the bottleneck because selection is class-agnostic
anyway (D8).

**Rejected.** Larger YOLO variants cost more per frame for accuracy we do not
need — the scorer only needs a *region*, not a precise class or a tight box.
Classical detectors are class-specific and brittle. Transformer detectors are
heavier and add a dependency without changing the downstream logic.

---

### D2. Why ByteTrack?

**Problem.** Frame-level detections have no identity. "Is this the same person
as last frame?" is unanswerable from boxes alone, and both `track_persistence`
scoring and hysteresis need it.

**Options.** No tracking (match by IOU manually); ByteTrack; BoT-SORT; DeepSORT
with a re-ID embedding network.

**Chosen.** ByteTrack, via Ultralytics' built-in `tracker="bytetrack.yaml"`.

**Reason.** Ships with Ultralytics, no extra model to download, and its
low-confidence-box association step helps exactly where our footage is hardest
(underwater, motion blur). Good enough that a track ID is a useful *hint*.

**Rejected.** DeepSORT needs a separate re-ID model — more weight, more
dependency, for identity quality we compensate for spatially anyway (D11).
Manual IOU matching is what ByteTrack already does, but worse.

**Important caveat.** The `tracker=` argument must be passed explicitly.
Without it, `boxes.id` is `None` and every track silently has no ID — the
pipeline still runs, it just quietly loses all persistence.

---

### D3. Why does detection run on every frame, but crop decisions do not? <a id="d3"></a>

**Problem.** Running everything on every frame of a 4K video is slow. Which
stages can be sampled?

**Options.** Sample everything (detect every Nth frame); run everything every
frame; split the rates.

**Chosen.** Detection, tracking and scoring every frame; crop decisions every
`FRAME_SAMPLE_INTERVAL_MS` (200 ms).

**Reason.** Tracking is *sequential* — ByteTrack associates boxes by assuming
small frame-to-frame movement. Feed it every 5th frame and subjects appear to
teleport, association fails, and track IDs churn. This was confirmed
empirically in Phase 2. Scoring inherits the same constraint: optical flow
needs consecutive frames, and persistence counts them.

Crop decisions have no such constraint. A camera operator does not re-aim 60
times a second, and smoothing interpolates between decision points anyway.

**Rejected.** Sampling detection breaks tracking, which breaks persistence,
which breaks hysteresis — the failure cascades through every later stage.
Deciding the crop every frame wastes work and, worse, injects per-frame
detector noise straight into the crop path.

---

### D4. Why time-based sampling instead of a fixed frame count?

**Problem.** The datasets span 23.98, 24, 25, 29.97 and 30 fps.

**Chosen.** Every interval is configured in milliseconds and converted per
video via `video_utils.ms_to_frames(ms, fps)`.

**Reason.** "Every 5 frames" is 208 ms at 24 fps but 167 ms at 30 fps — the
system would behave differently on each video for no principled reason. The
same argument applies to `HYSTERESIS_DURATION_MS` and `SUBJECT_LOST_GRACE_MS`:
"half a second of sustained lead" is a statement about *content*, not about
frame counts.

---

### D5. Why downscale frames before detection?

**Problem.** Several dataset videos are 3840×2160. YOLO at native 4K, every
frame, is needlessly expensive.

**Chosen.** Detect on a copy no wider than `DETECTION_MAX_WIDTH` (960), scale
every bbox back to full resolution before returning.

**Reason.** Detection accuracy for subjects that occupy a meaningful fraction
of the frame does not improve past ~960px input. Output quality is completely
unaffected because cropping always operates on the original frame.

---

### D6. Why a motion-saliency fallback? <a id="d6"></a>

**Problem.** COCO has 80 classes; the world does not. The Dataset 2 underwater
clip contains an octopus, which COCO has never heard of.

**Chosen.** When the best YOLO confidence in a frame falls below
`DETECTION_CONFIDENCE_FALLBACK_THRESHOLD`, add frame-difference blobs as extra
candidates.

**Reason.** Whatever is *moving* is usually what matters, regardless of whether
it can be named. This is the safety net for unknown classes, degraded
visibility, and unusual camera work. In practice it carries entire clips: on
the 4K kite video the motion fallback supplied the primary subject on 36 of 37
decisions.

**Rejected.** Replacing YOLO's output with motion blobs discards good
detections; adding to it costs nothing since the scorer ranks them together.

---

### D7. Why face-priority for `person` boxes?

**Problem.** For a talking-head video, a full-body box centres the crop on the
torso, putting the face near the top edge or out of frame in 9:16.

**Chosen.** Detect a face inside each `person` box (Haar cascade) and, if
found, replace the candidate bbox with the face box.

**Reason.** Interviews, podcasts and speeches are a large fraction of Dataset 1,
and face-centred framing is simply correct for them. Validated on
`2FgBOgck_K0.mp4`, where the face source was chosen on 110 of 125 decisions.

**Rejected.** A face-detection *model* (DNN/MediaPipe) would be more accurate
but adds a dependency; the Haar cascade is already in OpenCV, and a missed face
degrades gracefully to the person box.

**Caveat.** Haar is frontal-only and misses profile views. Acceptable, because
a miss falls back to the person box rather than failing.

**Note.** OpenCV must stay on 4.x — `CascadeClassifier` broke for this use in
5.0.0. `requirements.txt` pins `opencv-python==4.13.0.92`.

---

## Scoring

### D8. Why is scoring class-agnostic? <a id="d8"></a>

**Problem.** Should an object's class influence how interesting it is?

**Options.** Weight classes by an importance table (person > animal > vehicle);
restrict to a whitelist; ignore class entirely.

**Chosen.** Ignore class. The class name is recorded for debugging and never
used for ranking.

**Reason.** This is the single most valuable robustness property in the system,
and Dataset 2 proved it. YOLO labelled the same octopus a *motorcycle*, a
*teddy bear* and a *dog* across nearby frames. Any class-weighted scheme would
have produced wildly different importance for an unchanging subject. Because
selection depends only on size, position, motion, confidence and persistence,
the system still tracked the right region.

**Rejected.** A class-importance table encodes assumptions that break the
moment the detector is wrong or the subject is out of distribution — which, on
this dataset, is often. A whitelist would have discarded the octopus entirely.

---

### D9. Why these five score components?

| Component | Question it answers | Why it matters |
|---|---|---|
| `confidence` | Is this real? | Suppresses spurious boxes |
| `relative_size` | Is it prominent? | A subject filling the frame is the subject |
| `centrality` | Did the operator frame it? | The original framing encodes intent |
| `motion_magnitude` | Is it doing something? | Action draws the eye; also the fallback signal (D6) |
| `track_persistence` | Has it been here? | Distinguishes a real subject from a one-frame flicker |

Each is normalised to `[0, 1]` before weighting, so the weights in
`SCORE_WEIGHTS` mean exactly what they appear to mean, and a fast car and a
static speaker are measured on the same scale.

---

### D10. Why is motion normalised as *fraction of frame width per second*? **[P3]**

**Problem.** The original implementation used `min(1.0, avg_flow_px / 15.0)` —
a raw pixel threshold.

**Chosen.** Convert to `fraction_of_flow_map_width × fps`, normalised against
`MOTION_SATURATION_FRACTION_PER_SEC` (0.30).

**Reason.** A raw pixel threshold silently means three different things:

1. **Resolution.** 15 px/frame is large motion at 640px wide and small at 4K.
2. **Flow map size.** Once flow is computed on a downscaled copy (D14),
   identical real motion reports magnitudes scaled by the same factor —
   measured at up to **4×** underestimation at 480px from a 1920px source.
3. **Frame rate.** The same physical speed displaces half as far per frame at
   60 fps as at 30 fps.

Normalising by flow-map width and multiplying by fps removes all three. Verified
directly: identical content delivered at 720p, 1080p and 4K now scores within
**0.0002** of itself.

**Known residual.** Flow at different *resolutions* still disagrees for
large-displacement regions, because Farneback's `winsize=15, levels=3` cannot
track displacements beyond roughly `winsize × 2^levels` pixels — so full
resolution under-reports fast motion. This does not affect the pipeline, which
always computes flow at a fixed `FLOW_MAX_WIDTH`, and the downscaled estimate is
the more accurate of the two. Documented rather than "fixed" because deepening
the pyramid would cost time for a regime we never run in.

---

### D11. Why does track persistence check spatial continuity? <a id="d11"></a>

**Problem.** ByteTrack recycles numeric IDs. On the Dataset 2 clip,
`track_id=5` was the diver's face early on and the octopus later.

**Chosen.** If a track ID reappears more than
`TRACK_ID_REUSE_DISTANCE_THRESHOLD` (0.3 of the frame diagonal) from where it
was last seen, reset its persistence.

**Reason.** Without this, a brand-new subject inherits a long-tracked subject's
persistence from its first frame, and — worse — the selector would treat it as
the incumbent and hand it the crop with *no hysteresis at all*, since hysteresis
only applies to challengers. A genuinely fast subject can cross 30% of the
diagonal, but not while also being lost and re-acquired.

---

### D12. Why does persistence saturate at a fixed time? **[P3]**

**Problem.** Persistence was normalised against `_max_persistence_seen`, a
running maximum that only ever grew.

**Chosen.** Normalise against `PERSISTENCE_SATURATION_MS` (2000 ms) of
continuous tracking, converted to frames per video.

**Reason.** With a running maximum, a subject tracked for 5000 frames drives the
denominator to 5000, so every other candidate's persistence collapses towards
zero and the component stops discriminating between them. Worse, it makes the
score gap between incumbent and challenger grow purely as a function of video
length, so hysteresis becomes progressively harder to satisfy the longer the
video runs. A fixed saturation point keeps the component bounded and
comparable, and "2 seconds of continuous tracking means established" is a
statement about content, consistent with D4.

---

## Subject selection (Phase 3)

### D13. Why hysteresis? <a id="d13"></a>

**Problem.** On the Dataset 1 interview, the two highest-scoring candidates sat
**0.03 apart** (0.535 vs 0.505). Frame-to-frame noise alone flips that ordering.
A crop following the instantaneous top score would flicker between two people.

**Options.** Always follow the top score; require a score margin; require a
sustained duration; require both.

**Chosen.** Both — a challenger must beat the incumbent by
`HYSTERESIS_SCORE_MARGIN` (0.15) **and** hold that lead continuously for
`HYSTERESIS_DURATION_MS` (500 ms).

**Reason.** The two conditions catch different failures. The margin alone still
switches on a single noisy frame that happens to spike past it. The duration
alone eventually switches on a 0.001 lead that persists by chance. Together
they require a lead that is both *decisive* and *stable*. 0.15 was chosen as
5× the observed 0.03 noise floor.

The lead must be **continuous**: a challenger that drops behind for even one
decision has its clock reset. Otherwise a candidate could accumulate credit
across unrelated moments and eventually trigger a switch it never earned.

**Rejected.** Following the top score is the exact failure mode this project
exists to avoid.

---

### D14. Why a lost-subject grace period? **[P3]**

**Problem.** If the followed subject is missing for a single frame — occlusion,
motion blur, a dropped detection — the naive response is to switch subjects.

**Chosen.** Hold the last crop target for `SUBJECT_LOST_GRACE_MS` (600 ms)
before adopting a replacement.

**Reason.** A momentary detection dropout is not the subject leaving. Switching
on it produces precisely the flicker hysteresis exists to prevent — and
hysteresis would not catch it, because a *missing* incumbent has no score to be
beaten by. The grace period is the hysteresis equivalent for absence.

Validated on `2FgBOgck_K0.mp4`: the subject vanished, the crop held for the full
600 ms, then committed with a cut — the only switch in the entire clip.

---

### D15. Why is subject matching spatial-first rather than by track ID? **[P3]**

**Problem.** To apply hysteresis, the selector must find "our subject" in the
current frame. `track_id` looks like the obvious key, and is not sufficient:
IDs get recycled (D11), IDs change after long occlusions, and motion-fallback
candidates have **no ID at all**.

**Chosen.** Three-tier matching — ID *plus* a spatial sanity check, then
strongest IOU, then nearest centre.

**Reason.** Each tier covers a failure of the one above. Tier 1 rejects
recycled IDs. Tier 2 survives ID changes and handles ID-less motion blobs.
Tier 3 handles fast subjects whose boxes no longer overlap between decisions.

The payoff is measurable on the diver/octopus clip: **23 distinct
source/class/ID labels but only 2 subject switches** in 35 s. YOLO kept
relabelling and re-IDing the same physical subject, and alternated between
`motion` and `yolo` sources; spatial matching held the crop steady through all
of it.

---

### D16. Why a cluster mode at all?

**Problem.** A single-subject crop can cut the story in half. In "child playing
with dog", framing only the child loses the dog and vice versa — the
*interaction* is the content.

**Chosen.** An optional `CROP_MODE="cluster"` that merges nearby, well-scoring
candidates into one region, transitively.

**Reason.** Some content has a subject; some has a *scene*. Making this a
configurable mode rather than automatic keeps behaviour explainable and honours
the "prefer configurable behaviour over hard-coded special cases" principle.

**Why transitive.** A spread-out group (child → ball → dog) has members that
are not individually close to the primary but are clearly one event. Re-testing
the *grown region* against the remaining pool captures the chain. Verified by
unit test: 4 members merge, one of which is further from the primary than the
merge distance itself.

**Why capped.** Transitivity can run away — a chain of neighbours could expand
the region until the crop is the whole frame, which is the opposite of
reframing. `CLUSTER_MAX_REGION_FRACTION` (0.55) is the safety valve.

---

### D17. Why is the cluster distance expressed as a fraction of the *crop width*? **[P3]** <a id="d17"></a>

**Problem.** The initial `CLUSTER_DISTANCE_THRESHOLD = 0.15` (a fraction of the
frame diagonal) was a guess. Measured against real footage it was badly wrong:
on the Dataset 2 person+dog clip, **75% of neighbours were rejected on distance
alone**, the closest decile sitting at 0.16 — just outside the threshold.
Cluster mode merged on only 3% of decisions, making it effectively identical to
dominant mode. (Score ratio, by contrast, was never the constraint: median 0.77
against a 0.6 threshold.)

**Options.** Raise the diagonal fraction to another hand-picked number; derive
it from geometry; learn it per content type.

**Chosen.** `CLUSTER_DISTANCE_FRACTION_OF_CROP = 0.9` — a fraction of the
**portrait crop width**, converted to a per-video threshold by
`SubjectSelector._cluster_distance_threshold()`.

**Reason.** The right question is not "are these subjects near each other?" but
**"can both fit inside the portrait crop at once?"** — if they cannot, merging
them only forces a zoom-out that shrinks both. That makes the crop's own width
the natural unit:

```
portrait_crop_width = frame_height × 9/16
threshold           = 0.9 × portrait_crop_width      (0.9 leaves an edge margin)
```

**Why not just pick a bigger diagonal fraction.** Because the same physical
criterion is a *different* diagonal fraction on differently-shaped frames:

| Source shape | Portrait crop | As fraction of diagonal |
|---|---|---|
| 16:9 (any resolution) | `h × 0.5625` | **0.276** |
| 2.35:1 (3840×1634) | `h × 0.5625` | **0.220** |
| 2.40:1 (3840×1600) | `h × 0.5625` | **0.216** |

Two of the 21 dataset videos are ultrawide (`ejx06woQGA0`, `Kfj1SJBaeuQ`), so
any single diagonal-relative constant is necessarily wrong for part of the
dataset. Note the value depends only on frame *shape*, not size — 1080p and 4K
16:9 give the identical 0.276, which is why the earlier constant looked
consistent while it was only ever tested on 16:9.

**Result.** On 16:9 this works out to 0.248 — reproducing the tuned value.
Merging on the person+dog clip rose from 3% to **79%**, subject switches stayed
at zero, and dead-zone stability slightly *improved* (35% → 42% of decisions
frozen).

**Honest caveat.** On the two ultrawide clips the change was **empirically
neutral** — merge rate, switches and stabilisation were unchanged over the
first 8 s, because the merges occurring there were already well inside the
tighter bound. The change is adopted because it is geometrically correct and
removes a known-wrong constant, not because it produced a measured improvement
on this dataset.

---

## Temporal smoothing (Phase 3)

### D18. Why smooth at all, and why three mechanisms?

**Problem.** Even a perfectly stable subject choice produces a jittery crop.
Three distinct causes, which no single filter addresses:

| Cause | Symptom | Mechanism |
|---|---|---|
| Detector noise | Box "breathes" a few px per frame | EMA |
| EMA never settling | Slow unmotivated drift on a still subject | Dead zone |
| Large target jumps | Visible lurch on switch or re-acquisition | Speed clamp |

**Reason for the dead zone specifically.** An EMA is asymptotic — it always
keeps moving towards its target, so a stationary subject with a noisy box
produces permanent slow creep. Only a dead zone can produce a genuinely *still*
camera. Measured on the person+dog clip: **41% of decisions completely frozen**.

---

### D19. Why a time constant instead of a fixed EMA alpha? **[P3]**

**Problem.** `alpha` is dimensionless; its effect depends entirely on how often
it is applied.

**Chosen.** `alpha = 1 - exp(-dt / tau)`, recomputed per step.

**Reason.** With a fixed alpha, doubling the decision rate halves the effective
smoothing — the same config would produce different camera feel on a 24 fps
clip and a 60 fps clip. With a time constant, `tau` means "how long to
converge" and means it identically everywhere. Same reasoning as D4. Verified by
unit test: 5×200 ms and 10×100 ms converge to the same position to within
`1e-5` px.

**Why position and size have different time constants.** Zoom reads as far more
intrusive than pan, so size uses 900 ms against position's 350 ms — the crop
follows the subject readily but resizes reluctantly.

---

### D20. Why cut on a subject switch instead of panning across? **[P3]**

**Problem.** When hysteresis confirms a switch, the target may be on the far
side of the frame. Ease across, or jump?

**Chosen.** Cut by default (`SUBJECT_SWITCH_BEHAVIOR="cut"`), with `"glide"`
available.

**Reason.** A slow pan across irrelevant content reads as *the tracker lost its
lock*. A cut reads as *an editor chose a different shot*. Every editing
convention in film and television agrees. Crucially, hysteresis has already
guaranteed the switch is deliberate — 500 ms of sustained, decisive lead — so
there is no risk of cutting on noise.

**Metrics consequence.** Cuts are excluded from `smoothed_path_length` and
reported separately from eased steps. Folding an intentional 311 px cut into
the same "max step" figure as eased motion makes a correct decision look like a
smoothing failure.

---

### D21. Why a pan speed clamp on top of the EMA?

**Problem.** The EMA moves proportionally to the error — `alpha × huge_delta`
is itself huge. A single bad detection can still lurch the crop.

**Chosen.** Cap movement at `MAX_PAN_SPEED_FRACTION_PER_SEC × frame_width × dt`.

**Reason.** It is the backstop for the case the EMA cannot handle, and it is
frame-rate independent for the same reason as D19. Observed engaging in
practice: on the diver clip, eased steps hit exactly the 230.4 px limit.

---

## Cropping (Phase 4)

### D24. Why is there no interpolation between decision points? **[P4]** <a id="d24"></a>

**Problem.** Crop decisions happen every 200 ms but frames arrive every ~40 ms.
Something has to produce a window for the frames in between.

**Options.** Hold the last decision until the next one (stepped motion); linearly
interpolate between consecutive decisions; run the smoother every frame.

**Chosen.** Run `CropTargetSmoother` every frame, easing towards whichever
decision is currently in force. There is no separate interpolation stage.

**Reason.** It is strictly better than interpolating:

* **No lookahead.** Interpolating from decision N to N+1 requires knowing N+1,
  so the renderer would have to run a full decision interval behind the decoder,
  buffering frames. Per-frame easing only ever needs the present.
* **No seams.** Piecewise interpolation is only as smooth as its joins —
  velocity changes abruptly at every decision point. An EMA has no joins.
* **Already frame-rate correct.** `alpha = 1 - exp(-dt/tau)` simply receives a
  smaller `dt`; motion per *second* is unchanged whether stepped 24 or 60 times
  a second (see D19).

The two-rate design is untouched: *decisions* are still sampled, only the easing
is per-frame. Cost is one exponential per frame, against ~40 ms of detection.

**Rejected.** Holding the last decision gives visibly stepped motion at 5 Hz.
Linear interpolation adds buffering and latency to produce a worse path.

---

### D25. Why clamp the target *before* smoothing rather than the window after? **[P4]** <a id="d25"></a>

**Problem.** The crop window must stay inside the frame. The obvious place to
enforce that is at the end — build the window, then push it back in bounds.

**Chosen.** Clamp the **target region before it reaches the smoother**. The
clamp in `build_window` remains, but only as a safety net.

**Reason.** Clamping last creates a feedback fight at frame edges. With a subject
near the left edge, the smoother keeps easing its state further left past the
boundary while the clamp keeps pulling the rendered window back to x=0. Two
things go wrong:

1. The window vibrates against the edge instead of settling, because each new
   target produces a small unclamped movement before being pulled back — the
   exact jitter Phase 3 exists to eliminate.
2. The smoother's internal state drifts to a position the camera is not actually
   at, so when the subject walks back inwards the crop lags by however far the
   state drifted.

Clamping first means the smoother only ever chases reachable positions, so its
state always matches the real window and the crop settles cleanly.

**Verified.** Clamping is idempotent (unit-tested: three successive clamps drift
`0.00e+00` px), which is what lets a settled edge target stop moving entirely. On
the edge-traverse clip, 44% of frames are pinned against a side edge while the
post-smoothing safety clamp fires on **0%** — the pre-clamp absorbs all of it.

**Instrumentation note.** This ordering means the flags on the finished
`CropWindow` are the wrong thing to measure: they describe only the safety net,
so a video whose subject spends half its time against an edge reports 0%
clamping. The pipeline therefore surfaces the *pre-smoothing* clamp flags
separately, and those are what the harness reports.

---

### D26. Why is dynamic zoom off by default? **[P4]**

**Problem.** Should the window shrink to frame the subject tightly, the way
Opus Pro does?

**Chosen.** `CROP_ZOOM_ENABLED = False` by default; available as a switch.

**Reason.** Resolution. A full-height 9:16 window is the largest portrait window
a landscape source can give, so it needs the least upscaling to reach the output
size. On a 720p source, a full-height window upscales 720 -> 1920; a 60% window
upscales 432 -> 1920, and the softness is clearly visible in side-by-side
previews of the same clip.

Tighter framing is genuinely better *when there is resolution to spare* — on 4K
even a 60% window is 1296px tall. So it is a switch, not a removal, in keeping
with the "prefer configurable behaviour over hard-coded special cases"
principle.

**Consequence.** With zoom off, vertical framing is inherited from the source:
the window is full frame height, so only horizontal position is under our
control. This is unavoidable for 16:9 -> 9:16 without zooming, not a defect.

---

### D27. What happens when the target cannot fit the window? **[P4]**

**Problem.** A 9:16 window is only 31.6% of the width of a 16:9 frame. A wide
subject, or a cluster region merging two subjects, frequently exceeds it —
measured at 25.1% of frames on the person+dog clip in cluster mode.

**Options.** Letterbox (pad to fit); zoom out; centre and crop through.

**Chosen.** Centre on the region, crop through it, and report
`target_fits=False`.

**Reason.** Letterboxing wastes the portrait canvas the reframing exists to fill,
and looks broken on a social feed. Zooming out is not available: the window is
already at full frame height, and 9:16 cannot be made wider without being made
taller. Cropping through keeps the most important part — the region's centre,
which is where the primary subject is — at full resolution.

Reporting rather than silently correcting matters: `target_fits` is what tells
you cluster mode is over-merging on a given video, which is otherwise invisible.

---

## Output

### D22. Why 9:16?

Portrait 9:16 is the native format of TikTok, Reels and Shorts, which is the
entire motivation for automated reframing. It is also the hardest case — the
most aggressive possible crop of a 16:9 source (about 31% of the width),
leaving the least room for error and making good subject tracking essential.

### D23. Why FFmpeg for rendering rather than OpenCV? *(Phase 5)*

`cv2.VideoWriter` has no concept of audio — it would silently produce a mute
output. FFmpeg can copy the original audio stream through untouched while the
video is re-encoded, and produces files with the container/codec combinations
social platforms accept. OpenCV remains the right tool for *reading* and
per-frame pixel work.

---

## Rendering (Phase 5)

### D28. Why is the frame rate passed as a rational, not a float? **[P5]** <a id="d28"></a>

**Problem.** The output must play at exactly the source's frame rate. Get it
even slightly wrong and audio drifts against video — inaudibly at first, then
obviously by the end of a long clip.

**Options.** Use OpenCV's `CAP_PROP_FPS` float; round it to 2dp; read the exact
rational from FFprobe.

**Chosen.** FFprobe's `r_frame_rate`, passed to FFmpeg verbatim as a string
(`24000/1001`), for both the raw input and the output timebase.

**Reason.** NTSC-derived rates are *defined* as rationals — 24000/1001,
30000/1001, 60000/1001 — and are not exactly representable as decimals. The
dataset contains all three, plus exact 25/1 and 24/1. A float carries a small
per-frame duration error; over 4300 frames (the 59.94fps clip) that accumulates.
Rounding to 23.98 is far worse: an error of ~0.0002 fps compounds to roughly a
quarter-second of drift over three minutes.

Passing the rational makes the output timebase *identical* to the source's, so
drift is impossible by construction rather than merely small. Unit-tested across
all five rates in the dataset, and re-verified on the written file after every
render.

---

### D29. Why copy audio instead of re-encoding it? **[P5]**

**Problem.** The audio has to get from source to output.

**Chosen.** `-c:a copy` when the source codec is MP4-legal (AAC or MP3),
re-encode to AAC otherwise.

**Reason.** A copy is bit-exact and instant — no generation loss, no CPU. Every
video in both datasets is AAC, so in practice the audio is never touched. The
re-encode branch exists because Opus, Vorbis and PCM cannot be copied into an
MP4 that players reliably open; producing a technically-valid file that some
devices refuse would be worse than a transparent 192k transcode.

---

### D30. Why is `-shortest` avoided on a full render? **[P5]** <a id="d30"></a>

**Problem.** Video and audio streams rarely end at exactly the same instant, so
which one defines the output length?

**Chosen.** Neither is forced on a full render. `-shortest` is applied *only*
when rendering a slice (`--max-seconds`).

**Reason.** This was found by measurement, not assumption. On the interview clip
the source's audio stream is 26.122s while its video stream is 26.067s — the
audio genuinely runs ~55ms past the last video frame, and the container reports
the longer figure as the file's duration. An earlier manual workaround used
`-shortest` and produced a 26.067s file: it was **silently discarding real
audio**.

Dropping it makes the output reproduce the source's stream structure faithfully,
and output duration then matches the source exactly (26.122s vs 26.122s,
verified).

The partial case is genuinely different: there, the audio is full-length while
only N seconds of video were rendered, so it *must* be cut.

---

### D31. Why pipe frames to FFmpeg instead of writing an intermediate file? **[P5]**

**Problem.** How do the cropped frames reach the encoder?

**Options.** Write a lossless intermediate then encode it; write PNGs then
encode; pipe raw frames to FFmpeg's stdin.

**Chosen.** Pipe raw BGR24 to stdin, encode and mux in one pass.

**Reason.** An intermediate costs a full extra pass over the data plus a large
temporary file — a lossless 1080×1920 intermediate for a three-minute clip is
tens of gigabytes. Piping keeps it to a single pass with nothing on disk but the
final output. `bgr24` is specified because that is OpenCV's native channel
order; declaring `rgb24` would swap red and blue in every frame.

FFmpeg's stderr goes to a temp file rather than a pipe, because a pipe can fill
and deadlock the encoder while frames are still being written into stdin.

---

### D32. Why verify the output after writing it? **[P5]**

**Problem.** A render can "succeed" and still be wrong.

**Chosen.** Probe the finished file and check codec, pixel format, dimensions,
frame rate against the source, frame count against frames written, audio
presence, and duration. Report failures and exit non-zero.

**Reason.** Every failure mode here produces a file that opens and plays. Audio
silently absent because a map was wrong; frame rate subtly off; fewer frames
than were fed in. None of these announce themselves, and all of them are cheap
to detect afterwards. Given the encode itself takes minutes, a second of probing
is free insurance — and it is what lets `render.py` be used in a script.

---

### D33. Why render at `avg_frame_rate` when it disagrees with `r_frame_rate`? **[P6]** <a id="d33"></a>

**Problem.** D28 established that the frame rate must be an exact rational. It
did not establish *which* rational, and the container offers two.

**Options.** Always `r_frame_rate` (the nominal rate); always `avg_frame_rate`;
choose between them.

**Chosen.** `avg_frame_rate` when it differs from `r_frame_rate` by more than
0.2%, otherwise `r_frame_rate`.

**Reason.** Found by measurement, on the dataset's 59.94fps clip. Its container
stores presentation timestamps in **milliseconds**, and 16.683ms is not
representable at that precision — so frames alternate between 16ms and 17ms
intervals. Over 4213 frames the rounding accumulates and the source's real
timeline runs **70.801s**, against the 70.287s that 4213 frames at 60000/1001
implies.

Rendering at the nominal rate produced video half a second shorter than the
source's own timeline while the audio was copied at full length, so the two
drifted apart progressively — around 0.5s by the end, where ~100ms is already
visible as bad lip sync.

`avg_frame_rate` is frames divided by duration, so rendering at it reproduces
the source's timeline *by construction*: total video duration comes out
identical and audio stays locked.

**Why a tolerance rather than always using the average.** On a well-formed file
the two agree to within rounding — the 24fps clip reports 23.97602 nominal
against 23.97668 average, a difference in the fifth decimal that comes from the
duration field's own precision. Switching rates for that would replace a clean,
canonical rational (`24000/1001`) with an ugly derived one (`625000/26067`) for
no benefit. 0.2% is comfortably above the noise and far below the 0.75% real
divergence that mattered.

**Rejected.** Always using the nominal rate is what caused the bug. Always using
the average discards exact rationals on the 20 of 21 files that do not need it.

---

### D34. Why does a batch continue after one video fails? **[P6]**

**Problem.** Rendering 21 videos takes hours. What should happen when one fails?

**Chosen.** Catch per-video, print the traceback, record the failure, continue,
and exit non-zero at the end with the failures listed.

**Reason.** Aborting the batch means one unreadable file costs you the twenty
renders that would have succeeded — and you discover it hours later. Failing
loudly *per video* while completing the rest gives both the results and the
diagnosis in one pass. The non-zero exit code keeps it usable from a script;
`--skip-existing` then makes a re-run cheap, since the successful outputs are
left alone.

---

## Alternatives considered and rejected overall

| Alternative | Why rejected |
|---|---|
| End-to-end learned reframing model | No labelled training data; a black box cannot be explained or tuned per content type; the brief asks for an explainable pipeline |
| Saliency-map-only cropping (no detection) | Saliency has no object identity, so no tracking, no persistence and no hysteresis are possible |
| Kalman filter for smoothing | Models a constant-velocity subject; a talking head is not, and the added state buys nothing over EMA + dead zone for this task |
| Letterboxing an oversized target | Wastes the portrait canvas the reframing exists to fill (D27) |
| Interpolating crop coords between decisions | Needs lookahead and buffering, and produces a seamed path (D24) |
| `cv2.VideoWriter` for final output | Cannot carry audio at all, and is limited to whatever codecs the local build bundles (D23) |
| A lossless intermediate file before encoding | An extra full pass and tens of GB on disk, for nothing piping does not give (D31) |
| `-shortest` on a full render | Silently truncates audio that is legitimately longer than the video (D30) |
| Always rendering at the nominal frame rate | Desyncs sources whose timebase cannot express the frame interval (D33) |
| Aborting a batch on the first failure | One bad file would cost every remaining render (D34) |
| Class-importance weighting | See D8 — the detector's labels proved unreliable on real footage |
| Shot-boundary detection before selection | Would improve cut handling, but the lost-subject grace period (D14) already produces correct behaviour at shot changes. Worth revisiting in Phase 6 |
