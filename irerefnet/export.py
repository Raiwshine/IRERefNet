"""Draw a shared prediction set on two canvases. Export coordinates before display cropping."""

import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

PALETTE = [(60, 200, 60), (30, 150, 255), (255, 150, 30), (220, 60, 220), (30, 230, 230)]


def corners(row: np.ndarray) -> np.ndarray:
    cx, cy, width, height, _, _, angle = row
    u = np.array([np.cos(angle), np.sin(angle)]) * width / 2
    v = np.array([-np.sin(angle), np.cos(angle)]) * height / 2
    center = np.array([cx, cy])
    return np.array([center + u + v, center + u - v, center - u - v, center - u + v])


def export_view(root: Path, key: str, source: Path, image, rows, names, args, transform) -> None:
    h, w = image.shape[:2]
    border = args.output_crop_border
    if border < 0 or 2 * border >= min(h, w):
        raise ValueError(f"Invalid output crop border {border} for {w}x{h}")
    canvas, detections, lines = image.copy(), [], []
    for row in rows:
        category, score = int(row[5]), float(row[4])
        poly = corners(row)
        color = PALETTE[category % len(PALETTE)]
        cv2.polylines(canvas, [np.rint(poly).astype(np.int32)], True, color, args.line_width, cv2.LINE_AA)
        if not args.hide_labels:
            label = names[category] if args.hide_conf else f"{names[category]} {score:.2f}"
            anchor = poly[np.argmin(poly[:, 1])]
            x = max(0, min(w - 1, int(anchor[0])))
            y = max(14, min(h - 1, int(anchor[1]) - 4))
            cv2.putText(canvas, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        normalized = poly / [w, h]
        points = " ".join(f"{value:.8f}" for value in normalized.ravel())
        lines.append(f"{category} {points} {score:.6f}\n")
        detections.append(
            {
                "class_id": category,
                "class_name": names[category],
                "confidence": score,
                "xywhr": row[[0, 1, 2, 3, 6]].tolist(),
                "polygon_xy": poly.tolist(),
                "polygon_normalized": normalized.tolist(),
            }
        )
    if border:
        canvas = canvas[border:-border, border:-border]
    paths = {
        kind: root / kind / (key + suffix)
        for kind, suffix in [("images", ".png"), ("labels", ".txt"), ("json", ".json")]
    }
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", canvas)
    if not ok:
        raise OSError(f"Failed to encode {paths['images']}")
    encoded.tofile(paths["images"])
    paths["labels"].write_text("".join(lines), encoding="utf-8")
    record = {
        "source_image": source.name,
        "modality_canvas": root.name,
        "prediction_source": "RGB+IR fused OBB head",
        "coordinate_frame": "original image pixels",
        "image_shape_hw": [h, w],
        "angle_unit": "radian",
        "png_origin_xy_in_original": [border, border],
        "png_shape_hw": list(canvas.shape[:2]),
        "preprocess": asdict(transform),
        "detections": detections,
    }
    paths["json"].write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
