"""
detection.py
------------
Produces a list of "candidate regions of interest" for a given video frame,
using a hybrid strategy:

  1. YOLOv8 object detection (tracked across frames via ByteTrack) is the
     primary signal -- it identifies people, vehicles, animals, etc.

  2. When YOLO's confidence is low for a frame (e.g. underwater divers with
     color-cast distortion, or object classes it was never trained on like
     helicopters), we fall back to motion-based saliency: frame differencing
     highlights whatever is *moving*, which is usually the subject of
     interest even when it can't be classified.

  3. Optionally, faces are detected within "person" boxes so talking-head
     content (podcasts, interviews) crops tightly on the face rather than
     the full body.

Each candidate is returned as a CandidateRegion -- a lightweight, uniform
representation regardless of which method produced it, so downstream scoring
code doesn't need to care where a region came from.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional
import cv2
import numpy as np

from geometry import Bbox
import config


@dataclass
class CandidateRegion:
    """A single detected region of interest within one frame."""
    bbox: Bbox                      # (x1, y1, x2, y2) in pixels
    confidence: float                # 0-1, detector confidence (0 for pure motion blobs)
    source: str                      # "yolo" | "motion" | "face"
    class_name: Optional[str] = None # e.g. "person", "car", "dog" (None for motion blobs)
    track_id: Optional[int] = None   # persistent ID across frames, if tracked


class MotionDetector:
    """
    Fallback saliency detector based on frame differencing. Used when object
    detection confidence is too low to trust (e.g. content YOLO wasn't
    trained on, or degraded visibility like underwater footage).
    """

    def __init__(self):
        self._prev_gray: Optional[np.ndarray] = None

    def detect(self, frame: np.ndarray) -> List[CandidateRegion]:
        """Return motion-blob candidates for the given frame."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, config.MOTION_BLUR_KERNEL, 0)

        if self._prev_gray is None:
            self._prev_gray = gray
            return []

        diff = cv2.absdiff(self._prev_gray, gray)
        self._prev_gray = gray

        _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
        thresh = cv2.dilate(thresh, None, iterations=2)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < config.MOTION_MIN_CONTOUR_AREA:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            # Motion magnitude approximated by normalized contour area --
            # bigger, more energetic movement produces bigger diff blobs.
            candidates.append(
                CandidateRegion(
                    bbox=(float(x), float(y), float(x + w), float(y + h)),
                    confidence=0.0,  # not a classifier confidence
                    source="motion",
                )
            )

        # Keep only the largest few blobs to avoid noise flooding the scorer.
        candidates.sort(key=lambda c: (c.bbox[2] - c.bbox[0]) * (c.bbox[3] - c.bbox[1]), reverse=True)
        return candidates[: config.MOTION_MAX_CANDIDATES]


class FaceDetector:
    """
    Lightweight Haar-cascade face detector, used to refine "person" boxes
    into tighter face-centered crops for talking-head content.
    """

    def __init__(self):
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._cascade = cv2.CascadeClassifier(cascade_path)

    def detect_in_region(self, frame: np.ndarray, person_bbox: Bbox) -> Optional[Bbox]:
        """
        Search for a face within (and slightly around) a person's bounding
        box. Returns an absolute-coordinate face bbox, or None if not found.
        """
        x1, y1, x2, y2 = [int(v) for v in person_bbox]
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return None

        roi = frame[y1:y2, x1:x2]
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        faces = self._cascade.detectMultiScale(gray_roi, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

        if len(faces) == 0:
            return None

        # If multiple faces found in the region, take the largest.
        fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
        return (float(x1 + fx), float(y1 + fy), float(x1 + fx + fw), float(y1 + fy + fh))


class SubjectDetector:
    """
    Main entry point: combines YOLO detection+tracking, motion fallback, and
    face refinement into one unified per-frame candidate list.
    """

    def __init__(self):
        from ultralytics import YOLO  # imported here to keep module import fast if unused
        self._yolo = YOLO(config.YOLO_WEIGHTS_PATH)
        self._motion_detector = MotionDetector()
        self._face_detector = FaceDetector() if config.PRIORITIZE_FACE_FOR_PERSON else None

    def detect(self, frame: np.ndarray) -> List[CandidateRegion]:
        """
        Run detection on a single frame and return all candidate regions,
        deciding internally whether to trust YOLO or fall back to motion.

        Detection runs on a downscaled copy of the frame for performance
        (several dataset videos are 4K); bounding boxes are scaled back to
        the original frame's resolution before being returned, so cropping
        downstream always operates in full-resolution coordinates.
        """
        detect_frame, scale = self._prepare_detection_frame(frame)

        yolo_candidates = self._detect_yolo(detect_frame, frame, scale)

        best_conf = max((c.confidence for c in yolo_candidates), default=0.0)
        use_motion_fallback = best_conf < config.DETECTION_CONFIDENCE_FALLBACK_THRESHOLD

        candidates = list(yolo_candidates)
        if use_motion_fallback:
            motion_candidates = self._motion_detector.detect(detect_frame)
            candidates.extend(self._scale_candidates(motion_candidates, scale))

        return candidates

    @staticmethod
    def _prepare_detection_frame(frame: np.ndarray):
        """Downscale frame for detection if it exceeds DETECTION_MAX_WIDTH. Returns (frame, scale_factor)."""
        h, w = frame.shape[:2]
        if w <= config.DETECTION_MAX_WIDTH:
            return frame, 1.0

        scale = config.DETECTION_MAX_WIDTH / w
        new_size = (config.DETECTION_MAX_WIDTH, int(h * scale))
        resized = cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)
        return resized, scale

    @staticmethod
    def _scale_candidates(candidates: List[CandidateRegion], scale: float) -> List[CandidateRegion]:
        """Scale candidate bounding boxes from detection resolution back to original frame resolution."""
        if scale == 1.0:
            return candidates
        inv = 1.0 / scale
        for c in candidates:
            x1, y1, x2, y2 = c.bbox
            c.bbox = (x1 * inv, y1 * inv, x2 * inv, y2 * inv)
        return candidates

    def _detect_yolo(self, detect_frame: np.ndarray, full_frame: np.ndarray, scale: float) -> List[CandidateRegion]:
        """Run YOLOv8 with ByteTrack tracking enabled on the (possibly downscaled) frame, apply face refinement on the full-res frame."""
        results = self._yolo.track(
            detect_frame,
            persist=True,
            verbose=False,
            conf=config.YOLO_CONFIDENCE_THRESHOLD,
            tracker="bytetrack.yaml",  # must be explicit -- .id stays None otherwise
        )

        candidates: List[CandidateRegion] = []
        if not results or results[0].boxes is None:
            return candidates

        boxes = results[0].boxes
        names = results[0].names
        inv_scale = 1.0 / scale

        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i].item())
            class_name = names.get(cls_id, str(cls_id))

            if config.YOLO_TARGET_CLASSES is not None and class_name not in config.YOLO_TARGET_CLASSES:
                continue

            conf = float(boxes.conf[i].item())
            x1, y1, x2, y2 = [float(v) * inv_scale for v in boxes.xyxy[i].tolist()]
            track_id = int(boxes.id[i].item()) if boxes.id is not None else None

            bbox: Bbox = (x1, y1, x2, y2)
            source = "yolo"

            # Face-priority refinement: if this is a person and a face is
            # detectable, prefer the tighter face box for framing. Runs on
            # the full-resolution frame for accuracy.
            if class_name == "person" and self._face_detector is not None:
                face_bbox = self._face_detector.detect_in_region(full_frame, bbox)
                if face_bbox is not None:
                    bbox = face_bbox
                    source = "face"

            candidates.append(
                CandidateRegion(
                    bbox=bbox,
                    confidence=conf,
                    source=source,
                    class_name=class_name,
                    track_id=track_id,
                )
            )

        return candidates
