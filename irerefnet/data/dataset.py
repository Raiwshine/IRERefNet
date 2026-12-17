"""Six-channel YOLO dataset with shared transforms and on-the-fly union labels."""

from math import ceil
from pathlib import Path

import cv2
from PIL import Image
from ultralytics.data.dataset import YOLODataset
from ultralytics.utils import LOGGER

from .labels import as_yolo_label, label_path, read_boxes, union_boxes
from .pairs import pair_images, read_image, stack_pair


class PairedOBBDataset(YOLODataset):
    """Pair by file path so rectangular batching can safely reorder the visible images."""

    def __init__(self, *, data: dict, split: str, **kwargs):
        self.ir_dir = Path(data["path"]) / data[f"{split}_ir"]
        self.nc = len(data["names"])
        self.iou_threshold = float(data.get("fusion_match_iou_thr", 0.10))
        self.center_threshold = float(data.get("fusion_match_center_thr", 0.05))
        if data.get("fusion_merge_mode", "minarearect").lower() != "minarearect":
            raise ValueError("Only minarearect union labels are supported.")
        super().__init__(data=data, task="obb", **kwargs)

    def get_img_files(self, img_path: str) -> list[str]:
        pairs = pair_images(Path(img_path), self.ir_dir)
        self.ir_paths = {str(rgb): ir for _, rgb, ir in pairs}
        files = sorted(self.ir_paths)
        return files[: max(1, round(len(files) * self.fraction))]

    def get_labels(self) -> list[dict]:
        labels = []
        for index, name in enumerate(self.im_files, start=1):
            visible, infrared = Path(name), self.ir_paths[name]
            # Reading the header avoids decoding every image at dataset construction.
            with Image.open(visible) as image:
                width, height = image.size
            boxes = union_boxes(
                read_boxes(label_path(visible), self.nc),
                read_boxes(label_path(infrared), self.nc),
                width,
                height,
                self.iou_threshold,
                self.center_threshold,
            )
            labels.append(as_yolo_label(visible, (height, width), boxes))
            if index % 1000 == 0:
                LOGGER.info(f"{self.prefix}merged labels for {index}/{len(self.im_files)} pairs")
        if not any(len(item["cls"]) for item in labels):
            raise ValueError(f"No OBB labels found for {self.img_path}. Check both labels/ folders.")
        return labels

    def load_image(self, i: int, rect_mode: bool = True):
        if self.ims[i] is not None:
            return self.ims[i], self.im_hw0[i], self.im_hw[i]

        name = self.im_files[i]
        image = stack_pair(read_image(Path(name)), read_image(self.ir_paths[name], gray=True))
        h0, w0 = image.shape[:2]
        ratio = self.imgsz / max(h0, w0)
        if rect_mode:
            size = tuple(min(ceil(axis * ratio), self.imgsz) for axis in (w0, h0))
        else:
            size = (self.imgsz, self.imgsz)
        if size != (w0, h0):
            image = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)

        # Mosaic samples from this rolling buffer. Validation needs no image cache.
        if self.augment:
            self.ims[i], self.im_hw0[i], self.im_hw[i] = image, (h0, w0), image.shape[:2]
            self.buffer.append(i)
            if len(self.buffer) > self.max_buffer_length:
                old = self.buffer.pop(0)
                self.ims[old] = self.im_hw0[old] = self.im_hw[old] = None
        return image, (h0, w0), image.shape[:2]


def build_dataset(args, data, img_path, split, batch, stride):
    """Use identical image pairing and label rules during training and standalone evaluation."""
    training = split == "train"
    return PairedOBBDataset(
        data=data,
        split=split,
        img_path=img_path,
        imgsz=args.imgsz,
        batch_size=batch,
        augment=training,
        hyp=args,
        rect=args.rect or not training,
        cache=False,
        single_cls=args.single_cls,
        stride=int(stride),
        pad=0.0 if training else 0.5,
        prefix=f"{split}: ",
        classes=args.classes,
        fraction=args.fraction if training else 1.0,
    )
