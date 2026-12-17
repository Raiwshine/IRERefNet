"""Visible and infrared images must share a coordinate frame and a relative stem."""

from pathlib import Path

import cv2
import numpy as np

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def index_images(root: Path) -> dict[str, Path]:
    images = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            key = path.relative_to(root).with_suffix("").as_posix()
            if key in images:
                raise ValueError(f"Ambiguous image stem {key} in {root}")
            images[key] = path
    return images


def pair_images(visible: Path, infrared: Path) -> list[tuple[str, Path, Path]]:
    """Pair within a single split. Never search other splits for a missing partner."""
    if visible.is_file() and infrared.is_file():
        return [(visible.stem, visible, infrared)]
    if not visible.is_dir() or not infrared.is_dir():
        raise FileNotFoundError(f"Expected two files or two directories, got {visible} and {infrared}")
    rgb = index_images(visible)
    ir = index_images(infrared)
    if rgb.keys() != ir.keys():
        missing_ir = sorted(rgb.keys() - ir.keys())[:8]
        missing_rgb = sorted(ir.keys() - rgb.keys())[:8]
        raise ValueError(f"Unpaired images. Missing IR {missing_ir}, missing visible {missing_rgb}")
    if not rgb:
        raise ValueError(f"No image pairs under {visible} and {infrared}")
    return [(key, path, ir[key]) for key, path in rgb.items()]


def read_image(path: Path, *, gray: bool = False) -> np.ndarray:
    """Read 8-bit images via imdecode so paths with Unicode characters work on Windows."""
    flag = cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, flag) if data.size else None
    if image is None:
        raise ValueError(f"Unreadable image {path}")
    return image


def stack_pair(visible: np.ndarray, infrared: np.ndarray) -> np.ndarray:
    """Match training convention B,G,R,T,T,T. Ultralytics only reverses 3-channel inputs."""
    h, w = visible.shape[:2]
    if infrared.ndim != 2:
        raise ValueError("Expected a single grayscale infrared plane.")
    if infrared.shape != (h, w):
        infrared = cv2.resize(infrared, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.concatenate([visible, cv2.merge([infrared] * 3)], axis=2)
