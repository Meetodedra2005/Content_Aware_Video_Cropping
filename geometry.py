"""
geometry.py
-----------
Small, dependency-free geometry helpers for working with bounding boxes.

Kept separate from detection/scoring logic so these pure functions are easy
to unit-test and reuse (e.g. the cropping module in a later phase will also
need bbox math).

Bounding box convention used throughout this project:
    bbox = (x1, y1, x2, y2)  -- top-left and bottom-right corners, in pixels.
"""

from __future__ import annotations
from typing import Tuple
import math


Bbox = Tuple[float, float, float, float]


def bbox_area(bbox: Bbox) -> float:
    """Area of a bounding box in pixels^2."""
    x1, y1, x2, y2 = bbox
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def bbox_center(bbox: Bbox) -> Tuple[float, float]:
    """Center point (cx, cy) of a bounding box."""
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def relative_size(bbox: Bbox, frame_width: int, frame_height: int) -> float:
    """Bounding box area as a fraction of total frame area. Range: [0, 1]."""
    frame_area = frame_width * frame_height
    if frame_area <= 0:
        return 0.0
    return min(1.0, bbox_area(bbox) / frame_area)


def centrality(bbox: Bbox, frame_width: int, frame_height: int) -> float:
    """
    How close the bbox center is to the frame center, normalized to [0, 1]
    where 1.0 = dead center and 0.0 = a corner of the frame.
    """
    cx, cy = bbox_center(bbox)
    frame_cx, frame_cy = frame_width / 2.0, frame_height / 2.0

    # Max possible distance from center is to a corner of the frame.
    max_dist = math.hypot(frame_cx, frame_cy)
    if max_dist == 0:
        return 1.0

    dist = math.hypot(cx - frame_cx, cy - frame_cy)
    return max(0.0, 1.0 - (dist / max_dist))


def center_distance(bbox_a: Bbox, bbox_b: Bbox) -> float:
    """Euclidean distance between the centers of two bounding boxes."""
    ax, ay = bbox_center(bbox_a)
    bx, by = bbox_center(bbox_b)
    return math.hypot(ax - bx, ay - by)


def normalized_center_distance(bbox_a: Bbox, bbox_b: Bbox, frame_width: int, frame_height: int) -> float:
    """Center-to-center distance normalized by the frame diagonal. Range: [0, ~1+]."""
    diagonal = math.hypot(frame_width, frame_height)
    if diagonal == 0:
        return 0.0
    return center_distance(bbox_a, bbox_b) / diagonal


def iou(bbox_a: Bbox, bbox_b: Bbox) -> float:
    """Intersection-over-union of two bounding boxes. Range: [0, 1]."""
    ax1, ay1, ax2, ay2 = bbox_a
    bx1, by1, bx2, by2 = bbox_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_area = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
    if inter_area == 0:
        return 0.0

    union_area = bbox_area(bbox_a) + bbox_area(bbox_b) - inter_area
    if union_area == 0:
        return 0.0

    return inter_area / union_area


def union_bbox(bbox_a: Bbox, bbox_b: Bbox) -> Bbox:
    """Smallest bounding box that contains both input boxes (used for cluster mode)."""
    ax1, ay1, ax2, ay2 = bbox_a
    bx1, by1, bx2, by2 = bbox_b
    return (min(ax1, bx1), min(ay1, by1), max(ax2, bx2), max(ay2, by2))


def clamp_bbox(bbox: Bbox, frame_width: int, frame_height: int) -> Bbox:
    """Clamp a bounding box so it stays within frame bounds."""
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(x1, frame_width))
    y1 = max(0, min(y1, frame_height))
    x2 = max(0, min(x2, frame_width))
    y2 = max(0, min(y2, frame_height))
    return (x1, y1, x2, y2)
