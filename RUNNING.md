# RUNNING.md — How to run this project, end to end

Everything you need to take a landscape video and get a 9:16 portrait video out.

Companion documents: **[HANDOVER.md](HANDOVER.md) is the full project handover**
(everything in one place). [workflow.md](workflow.md) explains *how the system
works*, [logic.md](logic.md) explains *why each decision was made*,
[workdone.md](workdone.md) tracks *status, bugs and test results*.

> **The short version.** One command does the whole job:
>
> ```bash
> python render.py <input.mp4> -o <output.mp4>
> ```
>
> Phases 1–5 are complete. That produces a finished 1080×1920 H.264 video with
> the original audio. Everything below is detail, verification and tuning.

---

## 1. Prerequisites

| Requirement | Version | Check |
|---|---|---|
| Python | 3.11+ | `python --version` |
| FFmpeg | on PATH | `ffmpeg -version` |
| opencv-python | **4.13.0.92** | `python -c "import cv2; print(cv2.__version__)"` |
| numpy | 2.4.4 | |
| ultralytics | 8.4.121 | `python -c "from ultralytics import YOLO; print('OK')"` |

Install the Python side:

```bash
pip install -r requirements.txt
```

> ⚠️ **Do not upgrade OpenCV to 5.x.** `CascadeClassifier` — used for the
> face-priority framing that talking-head content depends on — broke in 5.0.0.
> The pin in `requirements.txt` is deliberate.

FFmpeg is a separate system install (not pip). It is **required** — OpenCV
cannot write an audio stream at all, so rendering goes through FFmpeg.

**YOLO weights** (`yolov8n.pt`) are already in `src/`. If missing, Ultralytics
downloads them automatically on first run.

### One-line environment check

```bash
python -c "import cv2, numpy, ultralytics; print('cv2', cv2.__version__, '| numpy', numpy.__version__, '| ultralytics', ultralytics.__version__)"
```

---

## 2. Layout, and where to run commands

```
video_cropper/
├── data/
│   ├── Dataset1/          single-subject videos
│   ├── Dataset2/          multi-subject videos
│   └── synthetic_*.mp4    generated test clips
├── output/                previews, debug overlays, reports
├── src/                   all code — RUN EVERYTHING FROM HERE
└── workflow.md · logic.md · workdone.md · RUNNING.md
```

**All commands below are run from inside `src/`.** Paths like `../data/...` are
relative to it. This matters: several scripts resolve output paths relative to
the project root and expect to be launched from `src/`.

```bash
cd video_cropper/src
```

---

## 3. Verify the install (30 seconds, no video needed)

Start here. These are pure-logic tests — no video decoding, no YOLO — so they
fail fast and tell you the code itself is sound.

```bash
python test_phase3_units.py
```

```bash
python test_phase4_units.py
```

```bash
python test_phase5_units.py
```

Expect `24/24`, `15/15` and `17/17` checks passed.

---

## 4. Smoke test on a generated clip (~1 minute)

Confirms the full pipeline runs — decoding, YOLO, tracking, scoring, selection,
smoothing, crop geometry — without needing the datasets.

```bash
python generate_test_video.py
```

```bash
python test_cropping.py ../data/synthetic_test.mp4 --quiet
```

You want to see, under `INVARIANTS`, three `OK on all 150 frames` lines.

---

## 5. Run it — the main command

```bash
python render.py ../data/Dataset1/2FgBOgck_K0.mp4 -o ../output/final.mp4
```

That is the whole pipeline: detect → track → score → select subject → smooth →
crop to 9:16 → encode H.264 → mux the original audio. The result is finished and
playable anywhere.

It prints what it did and then **verifies the file it just wrote** — codec,
pixel format, dimensions, frame rate against the source, frame count, audio
presence, and duration:

```
VERIFICATION
  OK  H.264 / yuv420p, 1080x1920
  OK  frame rate 24000/1001 matches source (no drift)
  OK  625 frames written and present in the output
  OK  audio present (copied from aac)
  OK  duration 26.122s vs source 26.122s
```

If any line says `FAIL`, the file was written but should not be trusted — the
exit code is non-zero so it is safe to use in a script.

### Options

| Flag | Effect |
|---|---|
| `-o PATH` | output file (required) |
| `--mode cluster` | frame interacting subjects together (child + dog, divers) |
| `--zoom` | tighter framing; costs sharpness — see Section 8 |
| `--max-seconds N` | render only the first N seconds (audio is trimmed to match) |
| `--height N` | output height, default 1920; width follows 9:16 |
| `--crf N` | quality, lower is better; default 20, useful range 18–23 |
| `--preset NAME` | x264 speed/size tradeoff; default `medium` |
| `--no-audio` | render without audio |
| `--quiet` | suppress per-200-frame progress |

```bash
python render.py ../data/Dataset2/W23wqmMco6E.mp4 -o ../output/dog.mp4 --mode cluster --crf 18
```

**Speed:** roughly 5.5× slower than realtime — a 26-second clip takes about
2.5 minutes, dominated by detection, not encoding. Use `--max-seconds` while
you are still choosing settings.

---

## 5b. Inspecting the framing before committing to a render

`test_cropping.py` runs the same pipeline but writes a *silent* preview plus
framing metrics. It is the faster way to check whether the crop is doing the
right thing, and it renders a debug overlay showing the decisions.

```bash
python test_cropping.py ../data/Dataset1/2FgBOgck_K0.mp4 --quiet --preview ../output/preview.mp4
```

```bash
python test_cropping.py ../data/Dataset2/W23wqmMco6E.mp4 --quiet --mode cluster --max-seconds 20 --debug-video ../output/debug.mp4
```

In the debug overlay: **grey** = every candidate detected · **yellow** =
candidates merged by cluster mode · **green** = the chosen subject · **orange**
= the smoothed target · **thick white** = the 9:16 crop window, turning **red**
when pinned against a frame edge.

Use this to judge framing; use `render.py` to produce the deliverable.

---

## 6. How audio is handled

`render.py` does this for you; this section is so you know what it did.

- **AAC or MP3 source audio is copied bit-exact** (`-c:a copy`) — no
  re-encoding, no generation loss. Every video in both datasets is AAC.
- **Anything else** (Opus, Vorbis, PCM) is re-encoded to AAC at 192k, because
  those cannot live in an MP4 that players will reliably open.
- **A source with no audio** renders fine and produces a video-only file.
- **`--max-seconds`** trims the audio to the rendered length. A full render does
  *not* trim.

That last point matters. A source's audio stream is often slightly **longer**
than its video stream — on the interview clip, 26.122s of audio against 26.067s
of video, with the container reporting the longer figure. Passing `-shortest` on
a full render would silently cut that tail off, so the renderer deliberately
does not, and output duration therefore matches the source exactly.

**Sync.** The source frame rate is read as an exact rational (`24000/1001`) and
handed to FFmpeg unchanged. Using OpenCV's float instead — 23.976023976…, or a
rounded 23.98 — puts a small error in every frame's duration which accumulates
into audible drift by the end of a long clip. The verification step re-checks
the output's frame rate against the source for exactly this reason.

---

## 7. Reading the output

A healthy run on the interview clip looks like this:

```
INVARIANTS
  aspect ratio exactly 0.5625  : OK on all 625 frames
  window inside frame bounds        : OK on all 625 frames
  slice returns expected dimensions : OK on all 625 frames

SUBJECT CONTAINMENT (does the crop actually frame the subject?)
  subject centre inside : 623/625 (99.7%)
  subject fully inside  : 585/625 (93.6%)

MOTION (per frame, not per decision)
  eased centre step     : mean  3.122 px, max  29.342 px
  frames fully still    : 258/623 (41%)
```

| Line | What it means | What you want |
|---|---|---|
| `INVARIANTS` | Window is exactly 9:16 and inside the frame | **Always OK.** A violation is a hard bug — stop and report it |
| `subject centre inside` | Did the crop actually frame the subject? | **>95%.** The single most important number |
| `subject fully inside` | Was the whole subject box in frame? | Often lower, legitimately — a wide body or merged cluster cannot fit a 9:16 window |
| `subject switches` | How often the crop changed subject | Low. Frequent switching means hysteresis needs tuning |
| `frames fully still` | Frames the crop held completely still | Higher is calmer. 20–65% is typical |
| `pinned to left/right` | Frames clamped against a frame edge | Informational — normal when a subject stands near the edge |
| `target wider than win` | Target too wide for 9:16, cropped through | Expected in cluster mode (~25%) |

---

## 8. Tuning

Everything adjustable lives in [src/config.py](src/config.py), with the
reasoning written inline. The knobs you are most likely to want:

| Setting | Default | Raise it to… |
|---|---|---|
| `CROP_MODE` | `"dominant"` | `"cluster"` — frame interacting subjects together |
| `CROP_ZOOM_ENABLED` | `False` | `True` — tighter, Opus-style framing |
| `HYSTERESIS_SCORE_MARGIN` | `0.15` | make subject switching *harder* |
| `SMOOTHING_POSITION_TIME_CONSTANT_MS` | `350` | make the camera lazier / smoother |
| `SMOOTHING_DEADZONE_FRACTION` | `0.012` | hold still through more jitter |
| `MAX_PAN_SPEED_FRACTION_PER_SEC` | `0.6` | let the crop chase faster subjects |

**On `--zoom`:** it gives noticeably tighter framing, and noticeably softer
images. With zoom off, the window is full frame height — the largest portrait
crop the source can give, so it needs the least upscaling. With zoom on for a
720p source, a 243px-wide window is stretched to 720px and the softness is
visible. Use it when the source has resolution to spare (4K), not on 720p.

---

## 9. Checking the whole dataset

Runs a short slice of every video in both datasets and reports per-video health.
Useful after changing any threshold.

```bash
python sweep_datasets.py --seconds 8 --mode cluster
```

**This is slow — roughly 45–60 minutes** for all 21 videos, because four are 4K
and one is 59.94 fps. Output is line-buffered, so you can watch progress. To
sample quickly instead:

```bash
python sweep_datasets.py --seconds 3 --dataset 2
```

---

## 10. Troubleshooting

**`ERROR: video not found`** — you are not in `src/`. `cd video_cropper/src`.

**`ERROR: could not open video`** — FFmpeg/OpenCV cannot decode that file.
Check it plays: `ffplay yourfile.mp4`.

**It is very slow.** Expected: roughly 5.5× slower than realtime on 4K
(10 seconds of 4K ≈ 55 seconds of processing). Detection runs on every frame
because tracking requires it. Use `--max-seconds` while iterating.

**`AttributeError` on `cv2.CascadeClassifier`** — OpenCV 5.x is installed.
Downgrade: `pip install opencv-python==4.13.0.92`.

**The crop lost the subject.** Check `subject centre inside`. If it is low, the
subject is likely moving faster than `MAX_PAN_SPEED_FRACTION_PER_SEC` allows
(60% of frame width per second). All real dataset footage stays within this;
only the deliberately extreme synthetic clip does not.

**Preview has no sound.** Expected — see Section 6.

**Edge behaviour looks wrong.** No dataset video puts a subject against the
frame edge, so there is a purpose-built clip for it:

```bash
python generate_test_video.py --scenario edges && python test_cropping.py ../data/synthetic_edges.mp4 --quiet --debug-video ../output/edges.mp4
```

---

## 11. Command summary

```bash
cd video_cropper/src
```

| Goal | Command |
|---|---|
| Verify install | `python test_phase3_units.py && python test_phase4_units.py && python test_phase5_units.py` |
| Smoke test | `python generate_test_video.py && python test_cropping.py ../data/synthetic_test.mp4 --quiet` |
| **Produce the finished video** | `python render.py <input> -o ../output/final.mp4` |
| Multi-subject scenes | add `--mode cluster` |
| Tighter framing | add `--zoom` |
| Faster iteration | add `--max-seconds 15` |
| Check framing first | `python test_cropping.py <input> --quiet --debug-video ../output/debug.mp4` |
| Check whole dataset | `python sweep_datasets.py --seconds 8 --mode cluster` |

---

## 12. What is not built yet

**Phase 6 — polish.** Threshold tuning across the full dataset, batch processing
of a whole folder in one command, and final packaging.

Everything needed to take a landscape video and produce a finished 9:16 portrait
video with audio is in place. Current status, known limitations and full test
results are tracked in [workdone.md](workdone.md).
