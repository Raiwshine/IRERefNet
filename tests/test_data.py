"""Regression tests for pairing, polygon matching, and coordinate transforms."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from irerefnet.data.labels import Box, as_yolo_label, label_path, read_boxes, union_boxes
from irerefnet.data.pairs import pair_images, stack_pair
from irerefnet.inference import preprocess


class PairTest(unittest.TestCase):
    def test_paths_and_split_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            rgb = base / "visible/images/train"
            ir = base / "infrared/images/train"
            for directory in (rgb, ir, ir.parent / "val"):
                (directory / "road").mkdir(parents=True)
            visible = rgb / "road/frame.jpg"
            visible.touch()
            (ir.parent / "val/road/frame.png").touch()
            with self.assertRaises(ValueError):
                pair_images(rgb, ir)
            thermal = ir / "road/frame.png"
            thermal.touch()
            self.assertEqual(pair_images(rgb, ir), [("road/frame", visible, thermal)])
            self.assertEqual(label_path(visible), base / "visible/labels/train/road/frame.txt")
            (ir / "road/frame.jpg").touch()
            with self.assertRaises(ValueError):
                pair_images(rgb, ir)

    def test_six_channel_order(self):
        visible = np.full((8, 16, 3), [10, 20, 30], dtype=np.uint8)
        ir = np.full((8, 16), 55, dtype=np.uint8)
        image = stack_pair(visible, ir)
        np.testing.assert_array_equal(image[0, 0], [10, 20, 30, 55, 55, 55])

    def test_union_is_one_to_one_and_class_aware(self):
        points = np.array([[0.2, 0.2], [0.4, 0.2], [0.4, 0.4], [0.2, 0.4]], dtype=np.float32)
        visible = [Box(0, points), Box(0, points + 0.01)]
        thermal = [Box(1, points), Box(0, points + 0.02), Box(0, points + 0.5)]
        union = union_boxes(visible, thermal, 200, 160)
        self.assertEqual([item.category for item in union], [0, 0, 1, 0])
        self.assertIs(union[1], visible[1])
        self.assertGreater(float(union[0].points.max()), 0.41)

    def test_diagonal_rectangle_keeps_four_corners(self):
        diamond = Box(0, np.array([[0.5, 0.25], [0.75, 0.5], [0.5, 0.75], [0.25, 0.5]], dtype=np.float32))
        result = union_boxes([diamond], [diamond], 256, 256)[0]
        self.assertEqual(len(np.unique(result.points, axis=0)), 4)

    def test_empty_view_and_malformed_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            label = Path(tmp) / "sample.txt"
            self.assertEqual(read_boxes(label, 5), [])
            label.write_text("2 0.3 0.4\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "line 1"):
                read_boxes(label, 5)
        target = as_yolo_label(Path("sample.jpg"), (64, 64), [])
        self.assertEqual(target["cls"].shape, (0, 1))
        self.assertEqual(target["bboxes"].shape, (0, 4))

    def test_inverse_letterbox_with_border(self):
        batch, transform = preprocess(np.zeros((84, 124, 6), dtype=np.uint8), size=96, border=2)
        self.assertEqual(batch.shape, (1, 6, 96, 96))
        boxes = np.array([[48, 48, 16, 8, 0.9, 1, 0.3]], dtype=np.float32)
        actual = transform.restore(boxes)
        np.testing.assert_allclose(actual[0], [62, 42, 20, 10, 0.9, 1, 0.3], atol=1e-6)
