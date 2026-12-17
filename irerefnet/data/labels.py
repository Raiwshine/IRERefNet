"""Greedy same-class matching and minimum-area rectangles for paired OBB annotations."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Box:
    category: int
    points: np.ndarray  # normalized coordinates, shape (4, 2)


def label_path(image: Path) -> Path:
    """Replace only the innermost images/ component, preserving nested scene folders."""
    for parent in image.parents:
        if parent.name == "images":
            return (parent.with_name("labels") / image.relative_to(parent)).with_suffix(".txt")
    raise ValueError(f"Expected an images/ folder in {image}")


def read_boxes(path: Path, nc: int) -> list[Box]:
    """An absent or empty annotation file represents an empty view."""
    if not path.is_file():
        return []
    boxes = []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        fields = line.split()
        if not fields:
            continue
        try:
            category = float(fields[0])
            points = np.asarray(fields[1:], dtype=np.float32).reshape(4, 2)
            if not category.is_integer() or not 0 <= category < nc or not np.isfinite(points).all():
                raise ValueError
        except ValueError as error:
            raise ValueError(f"Invalid class or quadrilateral in {path} at line {number}") from error
        boxes.append(Box(int(category), points))
    return boxes


def _aabb(points: np.ndarray) -> tuple:
    return (*points.min(axis=0), *points.max(axis=0))


def _iou(a: tuple, b: tuple) -> float:
    """The original matching rule uses enclosing axis-aligned boxes, before OBB merging."""
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return float(intersection / (area_a + area_b - intersection + 1e-6))


def _merge(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    points = cv2.boxPoints(cv2.minAreaRect(np.concatenate([a, b])))
    sums = points.sum(axis=1)
    diffs = points[:, 1] - points[:, 0]
    order = [sums.argmin(), diffs.argmin(), sums.argmax(), diffs.argmax()]
    # A 45-degree diamond can tie on both diagonals. Preserve four distinct corners.
    return points[order] if len(set(order)) == 4 else np.roll(points, -int(sums.argmin()), axis=0)


def union_boxes(
    visible: list[Box],
    infrared: list[Box],
    width: int,
    height: int,
    iou_threshold: float = 0.10,
    center_threshold: float = 0.05,
) -> list[Box]:
    """Match each visible box at most once, then keep all unused infrared boxes."""
    size = np.asarray([width, height], dtype=np.float32)
    ir_points = [box.points * size for box in infrared]
    candidates = [(_aabb(p), p.mean(axis=0)) for p in ir_points]
    used = set()
    merged = []
    for box in visible:
        points = box.points * size
        bounds, center = _aabb(points), points.mean(axis=0)
        best_index, best_score = None, -1.0
        for j, (ir_bounds, ir_center) in enumerate(candidates):
            if j in used or box.category != infrared[j].category:
                continue
            iou = _iou(bounds, ir_bounds)
            dx, dy = (center - ir_center) / size
            distance = float(np.sqrt(dx * dx + dy * dy))
            if iou < iou_threshold and distance > center_threshold:
                continue
            score = iou + max(0.0, 1.0 - distance / max(center_threshold, 1e-6))
            if score > best_score:
                best_index, best_score = j, score
        if best_index is None:
            merged.append(box)
        else:
            used.add(best_index)
            merged.append(Box(box.category, _merge(points, ir_points[best_index]) / size))
    merged.extend(box for i, box in enumerate(infrared) if i not in used)
    return merged


def as_yolo_label(path: Path, shape: tuple[int, int], boxes: list[Box]) -> dict:
    """Ultralytics expects normalized xywh bounds in addition to the four-corner segments."""
    segments = [box.points for box in boxes]
    polygons = np.asarray(segments, dtype=np.float32).reshape(-1, 4, 2)
    low, high = polygons.min(axis=1), polygons.max(axis=1)
    return {
        "im_file": str(path),
        "shape": shape,
        "cls": np.asarray([box.category for box in boxes], dtype=np.float32).reshape(-1, 1),
        "bboxes": np.concatenate([(low + high) * 0.5, high - low], axis=1),
        "segments": segments,
        "normalized": True,
        "bbox_format": "xywh",
    }
