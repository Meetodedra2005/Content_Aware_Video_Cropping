"""
config.py
---------
Central configuration for the content-aware video cropping pipeline.

All tunable parameters live here so the algorithm can be adapted to different
content types (talking heads, drone shots, underwater footage, multi-subject
action scenes, etc.) without touching the core logic. This is what makes the
solution "widely adaptable" rather than hard-coded to one video genre.
"""

import os

# ---------------------------------------------------------------------------
# Frame sampling
# ---------------------------------------------------------------------------
# IMPORTANT: detection + tracking (YOLO/ByteTrack) must run on EVERY frame --
# tracking is inherently sequential, and skipping frames breaks the tracker's
# frame-to-frame association (confirmed empirically: track IDs reset when
# called on sampled frames instead of consecutive ones).
#
# FRAME_SAMPLE_INTERVAL_MS instead governs how often we make *crop decisions*
# (subject selection + smoothing, Phase 3/4) -- e.g. we don't need to
# recompute the crop window every single frame, just periodically, then
# interpolate between decision points for a smooth camera path.
#
# Defined in milliseconds (not frame count) because dataset videos span
# multiple frame rates (24/25/30/59.5fps observed) -- a fixed frame count
# would mean a different real-world time interval on each video. Convert to
# an actual frame count per-video using video_utils.ms_to_frames(fps).
FRAME_SAMPLE_INTERVAL_MS = 200  # make a crop decision ~5x per second

# ---------------------------------------------------------------------------
# Detection performance (resolution downscaling)
# ---------------------------------------------------------------------------
# Several dataset videos are 4K (3840x2160+). Running YOLO at native
# resolution on every frame is unnecessarily slow -- detection accuracy
# doesn't meaningfully improve past a certain input size for typical subject
# scales. We detect on a downscaled copy and scale bounding boxes back up to
# full resolution before cropping, so output quality is unaffected.
DETECTION_MAX_WIDTH = 960  # downscale detection input to this width (keeps aspect ratio)

# Dense optical flow (Farneback, used for the motion_magnitude score component)
# is far more expensive per-pixel than YOLO inference and was originally run on
# the full-resolution frame -- which silently cancelled out DETECTION_MAX_WIDTH
# on 4K sources. We only ever consume a *region average* of the flow field, so
# a small map is entirely sufficient. Bbox coordinates are mapped into this
# resolution when sampling.
FLOW_MAX_WIDTH = 480

# ---------------------------------------------------------------------------
# Output format
# ---------------------------------------------------------------------------
TARGET_ASPECT_RATIO = (9, 16)  # width:height -> portrait mode

# ---------------------------------------------------------------------------
# Crop window sizing (Phase 4)
# ---------------------------------------------------------------------------
# Whether the crop window may shrink to frame the subject more tightly.
#
# Default OFF, and the reason is output quality. A 9:16 window taken at full
# frame height is the LARGEST portrait window a landscape source can give, so it
# needs the least upscaling to reach the output resolution. Any zoom-in throws
# pixels away: on a 720p source, a full-height window upscales 720 -> 1920 to
# fill a 1080x1920 output, while a 60%-height window upscales 432 -> 1920. The
# second is visibly softer.
#
# Turn it on for tighter, more dynamic framing (closer to how Opus Pro frames a
# talking head) when the source has resolution to spare -- e.g. 4K, where even a
# 60% window is still 1296px tall and upscaling is not a concern.
CROP_ZOOM_ENABLED = False

# When zoom is enabled: how much breathing room to leave around the target
# region, as a fraction of its size added to each side. A subject framed edge to
# edge looks cramped and leaves the smoother no slack before the subject clips.
CROP_PADDING_FRACTION = 0.25

# When zoom is enabled: the smallest the window may become, as a fraction of
# frame height. This is the floor that stops a small target (a face box is often
# under 10% of frame height) from producing an extreme, unusable zoom.
CROP_MIN_HEIGHT_FRACTION = 0.6

# ---------------------------------------------------------------------------
# Rendering (Phase 5)
# ---------------------------------------------------------------------------
# Height of the rendered portrait video; width follows TARGET_ASPECT_RATIO.
# 1920 (i.e. 1080x1920) is the resolution the social platforms expect.
#
# Note this usually means UPSCALING: a 9:16 window cut from a 1080p frame is
# 607px wide, so reaching 1080 wide is a ~1.8x enlargement. That is inherent to
# reframing landscape into portrait, not a flaw in the renderer -- but it is why
# CROP_ZOOM_ENABLED defaults to False, since zooming compounds it.
OUTPUT_HEIGHT = 1920

# H.264 quality. CRF is the quality knob: lower is better and larger, and the
# useful range is roughly 18 (visually lossless) to 28 (soft). 20 keeps
# re-compression artefacts invisible on the kind of footage in the datasets.
H264_CRF = 20

# Encoder speed/compression tradeoff. "medium" is x264's own default and a
# sensible balance; "slow" buys a few percent bitrate, "veryfast" saves time.
H264_PRESET = "medium"

# Only used when the source audio has to be re-encoded (i.e. it is not already
# AAC or MP3, which are copied through untouched).
AUDIO_BITRATE = "192k"

# ---------------------------------------------------------------------------
# YOLO object detection
# ---------------------------------------------------------------------------
# Resolved relative to THIS file, not the working directory. The previous value
# was the cwd-relative "src/yolov8n.pt", which only ever worked because a stray
# duplicate happened to sit at src/src/yolov8n.pt -- deleting that copy, or
# running from anywhere other than src/, broke model loading. If the bundled
# weights are absent, the bare name is used and Ultralytics downloads them.
_BUNDLED_WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "yolov8n.pt")
YOLO_WEIGHTS_PATH = _BUNDLED_WEIGHTS if os.path.exists(_BUNDLED_WEIGHTS) else "yolov8n.pt"
YOLO_CONFIDENCE_THRESHOLD = 0.35   # detections below this are discarded
YOLO_TARGET_CLASSES = None         # None = all COCO classes; or restrict e.g. {"person", "car", "dog"}

# Below this confidence, we don't trust the detector for this frame/region
# and fall back to motion-based saliency instead (e.g. underwater divers,
# helicopters -- classes/conditions YOLO's COCO weights weren't trained for).
DETECTION_CONFIDENCE_FALLBACK_THRESHOLD = 0.40

# ---------------------------------------------------------------------------
# Motion saliency (fallback detector)
# ---------------------------------------------------------------------------
MOTION_MIN_CONTOUR_AREA = 500       # ignore tiny noise blobs (in pixels^2)
MOTION_BLUR_KERNEL = (21, 21)       # Gaussian blur before frame differencing
MOTION_MAX_CANDIDATES = 5           # cap how many motion blobs we consider per frame

# Optical-flow magnitude at which the motion_magnitude score component
# saturates at 1.0, expressed as a fraction of FRAME WIDTH TRAVELLED PER
# SECOND (0.30 = a subject crossing 30% of the frame width each second).
#
# Deliberately not "pixels per frame". Farneback reports displacement in pixels
# of whatever image it was given, so a raw pixel threshold silently means three
# different things: it changes with source resolution (15px is a large motion
# at 640px wide and a small one at 4K), it changes with FLOW_MAX_WIDTH (flow
# computed on a 480px copy of a 1920px frame reports magnitudes 4x smaller for
# identical real motion), and it changes with frame rate (the same physical
# speed displaces half as much per frame at 60fps as at 30fps). Normalizing by
# flow-map width and multiplying by fps removes all three dependencies.
MOTION_SATURATION_FRACTION_PER_SEC = 0.30

# ---------------------------------------------------------------------------
# Interest scoring weights
# ---------------------------------------------------------------------------
# interest_score = w_conf * confidence
#                + w_size * relative_size
#                + w_center * centrality
#                + w_motion * motion_magnitude
#                + w_persist * track_persistence
#
# These are normalized (0-1 each) before weighting, so weights directly
# reflect relative importance. Tune per content type if needed.
SCORE_WEIGHTS = {
    "confidence": 0.25,
    "relative_size": 0.20,
    "centrality": 0.20,
    "motion_magnitude": 0.20,
    "track_persistence": 0.15,
}

# ---------------------------------------------------------------------------
# Subject selection / switching behavior
# ---------------------------------------------------------------------------
# Prevents the crop from flickering between subjects every frame. A new
# subject must beat the current primary by this margin, and sustain it for
# HYSTERESIS_DURATION_MS, before we switch the crop target. Time-based for
# the same reason as FRAME_SAMPLE_INTERVAL_MS -- consistent behavior across
# the dataset's mixed frame rates.
HYSTERESIS_SCORE_MARGIN = 0.15
HYSTERESIS_DURATION_MS = 500  # ~half a second of sustained lead before switching

# ---------------------------------------------------------------------------
# Track ID reuse safeguard
# ---------------------------------------------------------------------------
# ByteTrack recycles numeric IDs after a track is lost for a while. If a new,
# unrelated subject gets assigned a previously-used ID, naively trusting
# track_persistence would treat it as a long-tracked subject from frame one.
# We guard against this by checking spatial continuity: if a track_id's bbox
# jumps further than this (as a fraction of frame diagonal) between sightings,
# we treat it as a reused ID for a different subject and reset persistence.
TRACK_ID_REUSE_DISTANCE_THRESHOLD = 0.3

# How long a subject must be continuously tracked before its persistence
# component counts as "fully established" (score contribution = 1.0).
# Normalizing against a fixed time cap rather than the max persistence seen so
# far keeps the component bounded and comparable throughout a video: with a
# running max, a subject tracked for 5000 frames pushes every other candidate's
# persistence towards zero, so the component stops discriminating and hysteresis
# can never be satisfied. Time-based (not frame-based) for mixed-fps sources.
PERSISTENCE_SATURATION_MS = 2000
# "dominant": always crop tightly on the single highest-scoring subject.
# "cluster":  if 2+ high-scoring subjects are close together (e.g. a child
#             playing with a dog), merge their boxes into one crop region.
CROP_MODE = "dominant"  # "dominant" | "cluster"

# How far apart two subjects may be and still be merged, expressed as a
# fraction of the PORTRAIT CROP WIDTH (not of the frame diagonal).
#
# Derived rather than guessed. The useful question is not "are these subjects
# near each other" in the abstract, but "can both fit inside the portrait crop
# at once" -- if they cannot, merging them only forces a zoom-out that shrinks
# both. That makes the natural unit the crop's own width:
#     portrait_crop_width = frame_height * 9/16
# and 0.9 means "within 90% of a crop width of each other", leaving a margin so
# merged subjects are not jammed against the crop edges.
#
# Expressing it this way rather than as a fraction of the frame diagonal is what
# makes it aspect-ratio independent. As a fraction of the diagonal, the same
# physical criterion is 0.276 on any 16:9 source but only 0.220 on the dataset's
# 2.35:1 ultrawide clips (ejx06woQGA0, Kfj1SJBaeuQ) -- so a single diagonal-based
# constant is necessarily wrong for one of them. SubjectSelector converts this
# into a per-video threshold from the actual frame dimensions.
#
# History: was 0.15 of the frame diagonal, which measurement showed to be far
# too tight -- on the Dataset 2 person+dog clip it rejected 75% of neighbours on
# distance alone (closest decile 0.16), so cluster mode merged on only 3% of
# decisions and behaved almost identically to dominant mode. On 16:9 the current
# setting works out to 0.248 of the diagonal.
CLUSTER_DISTANCE_FRACTION_OF_CROP = 0.9

# A neighbour is only worth merging into the crop region if it is genuinely
# part of the same "action" -- not just any low-scoring box that happens to be
# nearby. Expressed as a fraction of the primary subject's score.
CLUSTER_MIN_SCORE_RATIO = 0.6

# Safety valve on cluster growth. Merging is transitive (child -> ball -> dog),
# so without a cap a chain of neighbours can expand the region until the crop
# is effectively the whole frame -- which defeats the purpose of reframing.
# Expressed as a fraction of total frame area.
CLUSTER_MAX_REGION_FRACTION = 0.55

# ---------------------------------------------------------------------------
# Subject re-identification between decision points
# ---------------------------------------------------------------------------
# To apply hysteresis we must answer "is the current top candidate the same
# physical subject we are already following?". track_id alone is not enough:
# ByteTrack reuses IDs (see above), changes an ID after a long occlusion, and
# motion-fallback blobs have no ID at all. So matching is spatial-first:
#   1. same track_id AND still spatially plausible -> same subject
#   2. otherwise, strongest bbox overlap above SUBJECT_MATCH_IOU_THRESHOLD
#   3. otherwise, nearest centre within SUBJECT_MATCH_DISTANCE_THRESHOLD
#      (covers fast movers whose boxes no longer overlap frame-to-frame)
SUBJECT_MATCH_IOU_THRESHOLD = 0.25
SUBJECT_MATCH_DISTANCE_THRESHOLD = 0.20  # fraction of frame diagonal

# If the subject we are following cannot be matched at all (walked out of
# frame, fully occluded, detector dropped it), hold the last known crop target
# for this long before giving up and adopting the new best candidate. Without a
# grace period a single bad frame would trigger an immediate subject switch,
# which is exactly the flicker hysteresis exists to prevent.
SUBJECT_LOST_GRACE_MS = 600

# ---------------------------------------------------------------------------
# Temporal smoothing of the crop target
# ---------------------------------------------------------------------------
# The selected region jumps by a few pixels every decision even for a
# stationary subject (detector noise, bbox breathing). Feeding that straight
# into the crop produces visible jitter, so the crop centre follows the target
# through an exponential moving average.
#
# Expressed as a TIME CONSTANT rather than an alpha coefficient: alpha is
# recomputed per step as 1 - exp(-dt / tau), which makes the smoothing
# behave identically regardless of fps or decision interval. A fixed alpha
# would smooth twice as aggressively at 60fps as at 30fps.
SMOOTHING_POSITION_TIME_CONSTANT_MS = 350
# Zoom is deliberately lazier than panning -- size changes read as much more
# intrusive than lateral movement, so the crop size converges more slowly.
SMOOTHING_SIZE_TIME_CONSTANT_MS = 900

# Dead zone: if the target has moved less than this (fraction of frame
# width/height) the crop does not move at all. This is what separates "the
# subject is standing still" from "the subject is slowly walking" -- pure EMA
# always creeps towards the target, producing a permanent slow drift.
SMOOTHING_DEADZONE_FRACTION = 0.012

# Hard ceiling on how fast the crop may pan, as a fraction of frame width per
# second. Prevents a whip-pan when the target makes a large jump.
MAX_PAN_SPEED_FRACTION_PER_SEC = 0.6

# What happens when hysteresis confirms a switch to a different subject:
#   "cut":   snap the crop to the new subject immediately (a hard cut, like an
#            editor switching camera -- reads as intentional)
#   "glide": pan smoothly across to the new subject
# "cut" is the default because a slow glide across the frame past irrelevant
# content looks like the system lost track, whereas a cut reads as a decision.
SUBJECT_SWITCH_BEHAVIOR = "cut"  # "cut" | "glide"

# ---------------------------------------------------------------------------
# Face-priority mode (useful for talking-head / podcast content)
# ---------------------------------------------------------------------------
# When True, if a face is detected within a "person" bounding box, we crop
# around the face region rather than the full body -- much better framing
# for speech/interview content.
PRIORITIZE_FACE_FOR_PERSON = True
