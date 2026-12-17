"""Prepare co-registered pairs and map rotated predictions back to the original pixels."""

from dataclasses import dataclass

import cv2
import numpy as np
import torch
from ultralytics.utils.nms import non_max_suppression


@dataclass(frozen=True)
class Letterbox:
    gain: float
    left: int
    top: int
    crop_border: int
    input_size: int

    def restore(self, rows: np.ndarray) -> np.ndarray:
        """Undo padding, scale and cropping on [cx, cy, w, h, confidence, class, angle]."""
        restored = rows.reshape(-1, 7).astype(np.float32, copy=True)
        restored[:, :2] -= [self.left, self.top]
        restored[:, :4] /= self.gain
        restored[:, :2] += self.crop_border
        return restored


def preprocess(image: np.ndarray, size: int, border: int = 0) -> tuple[torch.Tensor, Letterbox]:
    """Apply exactly the same crop and letterbox to all six input channels."""
    height, width = image.shape[:2]
    if image.ndim != 3 or image.shape[2] != 6:
        raise ValueError("Expected six channels with visible first, then infrared.")
    if border < 0 or 2 * border >= min(height, width):
        raise ValueError(f"Invalid crop border {border} for {width}x{height}")
    if border:
        image = image[border:-border, border:-border]
    h, w = image.shape[:2]
    gain = min(size / h, size / w)
    rw, rh = max(1, round(w * gain)), max(1, round(h * gain))
    left, top = (size - rw) // 2, (size - rh) // 2
    canvas = np.full((size, size, 6), 114, dtype=np.uint8)
    # OpenCV has different optimized kernels for 3 and 6 channels. Keep the original
    # per-modality resize for visual inference.
    for channels in (slice(0, 3), slice(3, 6)):
        resized = cv2.resize(image[:, :, channels], (rw, rh), interpolation=cv2.INTER_LINEAR)
        canvas[top : top + rh, left : left + rw, channels] = resized
    batch = torch.from_numpy(canvas).permute(2, 0, 1).contiguous().unsqueeze(0)
    return batch, Letterbox(gain, left, top, border, size)


@torch.inference_mode()
def predict_pair(model, image, *, size, border, conf, iou, max_det):
    batch, transform = preprocess(image, size, border)
    batch = batch.to(next(model.parameters()).device).float() / 255
    result = model(batch)
    raw = result[0] if isinstance(result, tuple) else result
    nc = len(model.names)
    if raw.ndim != 3 or raw.shape[1] != nc + 5:
        raise ValueError(f"Unexpected OBB head output {tuple(raw.shape)}")
    rows = non_max_suppression(raw, conf_thres=conf, iou_thres=iou, nc=nc, rotated=True, max_det=max_det)[0]
    if rows.shape[1] != 7 or not torch.isfinite(rows).all():
        raise ValueError("The OBB decoder returned invalid predictions.")
    return transform.restore(rows.cpu().numpy()), transform
