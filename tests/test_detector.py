"""End-to-end graph, checkpoint and paired OBB loss tests on CPU."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from ultralytics.cfg import get_cfg

from irerefnet.checkpoints import load_model
from irerefnet.data.dataset import build_dataset
from irerefnet.model import CONFIGS, IRERefNet, read_config


class DetectorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(3)
        torch.set_num_threads(min(2, torch.get_num_threads()))

    def test_legacy_layout_and_rectangular_forward(self):
        model = IRERefNet().eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 5185698)
        self.assertEqual(len(model.state_dict()), 997)
        self.assertIn("model.25.r2gaf3.alpha", model.state_dict())
        self.assertEqual(model.model[25].f, [2, 18, 20, 24])
        self.assertEqual(model.model[-1].f, [37, 40, 43])
        self.assertEqual(model.stride.tolist(), [8, 16, 32])
        with torch.inference_mode():
            output = model(torch.rand(1, 6, 96, 128))[0]
        self.assertEqual(output.shape, (1, 10, 252))
        self.assertTrue(torch.isfinite(output).all())

    def test_dual_baseline_and_checkpoint_reload(self):
        model = IRERefNet(CONFIGS / "dual_baseline.yaml").eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 4012498)
        with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
            path = Path(tmp) / "best.pt"
            torch.save({"model": model}, path)
            image = torch.rand(1, 6, 64, 64)
            torch.testing.assert_close(load_model(path)(image)[0], model(image)[0], rtol=0, atol=0)

    def test_four_priors_with_learnable_weights(self):
        cfg = read_config(CONFIGS / "irerefnet.yaml")
        cfg["hmtpm"]["use_intensity"] = True
        cfg["cpcs"]["learnable_weights"] = True
        cfg["r2gaf"]["learnable"] = True
        cfg["ircfm"]["use_prior"] = True
        model = IRERefNet(cfg).eval()
        self.assertIn("model.25.r2gaf5.alpha", dict(model.named_parameters()))
        self.assertEqual(model.model[25].suppress5.weight_logits.numel(), 2)
        with torch.inference_mode():
            self.assertTrue(torch.isfinite(model(torch.rand(1, 6, 64, 64))[0]).all())

    def test_paired_batch_and_obb_backward(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for modality in ("visible", "infrared"):
                images = root / modality / "images/val"
                labels = root / modality / "labels/val"
                images.mkdir(parents=True)
                labels.mkdir(parents=True)
                for i in range(2):
                    pixels = np.full((64, 64, 3), [10, 20, 30], dtype=np.uint8)
                    Image.fromarray(pixels).save(images / f"{i}.png")
                    (labels / f"{i}.txt").write_text("0 0.2 0.2 0.6 0.2 0.6 0.6 0.2 0.6\n", encoding="utf-8")
            data = {"path": root, "names": ["car"], "val_ir": "infrared/images/val", "channels": 6}
            args = get_cfg(overrides={"task": "obb", "imgsz": 64})
            ds = build_dataset(args, data, str(root / "visible/images/val"), "val", 2, 32)
            batch = ds.collate_fn([ds[0], ds[1]])
            self.assertEqual(batch["img"].shape[1], 6)
            self.assertEqual(batch["bboxes"].shape, (2, 5))
            # Pillow writes RGB. The six-channel loader preserves OpenCV BGR order.
            self.assertEqual(batch["img"][0, :3, 32, 32].tolist(), [30, 20, 10])
            batch["img"] = batch["img"].float() / 255
            model = IRERefNet(nc=1).train()
            model.args = args
            loss, _ = model(batch)
            self.assertTrue(torch.isfinite(loss).all())
            loss.sum().backward()
            self.assertIsNotNone(model.model[29].rgb_response[-1].weight.grad)
