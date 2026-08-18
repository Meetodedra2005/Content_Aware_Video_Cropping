"""
config.py
---------
Central configuration for the content-aware video cropping pipeline.

All tunable parameters live here so the algorithm can be adapted to different
content types (talking heads, drone shots, underwater footage, multi-subject
action scenes, etc.) without touching the core logic. This is what makes the
solution "widely adaptable" rather than hard-coded to one video genre.
"""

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

# ---------------------------------------------------------------------------
# Output format
# ---------------------------------------------------------------------------
TARGET_ASPECT_RATIO = (9, 16)  # width:height -> portrait mode

# ---------------------------------------------------------------------------
# YOLO object detection
# ---------------------------------------------------------------------------
YOLO_WEIGHTS_PATH = "src/yolov8n.pt"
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
# "dominant": always crop tightly on the single highest-scoring subject.
# "cluster":  if 2+ high-scoring subjects are close together (e.g. a child
#             playing with a dog), merge their boxes into one crop region.
CROP_MODE = "dominant"  # "dominant" | "cluster"

# Distance threshold for clustering, expressed as a fraction of frame
# diagonal. Two subjects closer than this (center-to-center) are merged
# when CROP_MODE == "cluster".
CLUSTER_DISTANCE_THRESHOLD = 0.15

# ---------------------------------------------------------------------------
# Face-priority mode (useful for talking-head / podcast content)
# ---------------------------------------------------------------------------
# When True, if a face is detected within a "person" bounding box, we crop
# around the face region rather than the full body -- much better framing
# for speech/interview content.
PRIORITIZE_FACE_FOR_PERSON = True
