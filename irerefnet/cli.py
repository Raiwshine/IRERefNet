"""Shared command-line options for local paths, devices and batch sizes."""

from argparse import ArgumentParser, ArgumentTypeError
from pathlib import Path

from . import CONFIGS, ROOT

__all__ = ["ROOT", "CONFIGS", "data_parser", "positive", "image_size"]


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise ArgumentTypeError("Expected a positive integer.")
    return number


def image_size(value: str) -> int:
    size = positive(value)
    if size % 32:
        raise ArgumentTypeError("Image size must be a multiple of 32.")
    return size


def data_parser(description: str, *, training: bool) -> ArgumentParser:
    parser = ArgumentParser(description=description)
    parser.add_argument("--data", type=Path, default=CONFIGS / "dronevehicle.yaml")
    parser.add_argument("--root", type=Path, help="Override the dataset root in --data.")
    parser.add_argument("--device", default="0", help="GPU index or cpu")
    parser.add_argument("--imgsz", type=image_size, default=640)
    parser.add_argument("--batch", type=positive, default=48 if training else 16)
    parser.add_argument("--workers", type=int, default=12 if training else 4)
    parser.add_argument("--project", type=Path, default=ROOT / "runs" / ("train" if training else "eval"))
    parser.add_argument("--name", help="Output subdirectory. Existing runs are automatically numbered.")
    return parser
