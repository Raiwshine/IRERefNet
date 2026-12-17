"""Invariants of the four IRERefNet components, independent of a dataset."""

import unittest

import torch

from irerefnet.model import CONFIGS, read_config
from irerefnet.nn import CPCS, IRCFM, R2GAF, IRRefinement
from irerefnet.nn.common import RGBIRSplit
from irerefnet.nn.hmtpm import ThermalPriorExtractor


class ThermalModulesTest(unittest.TestCase):
    def test_split_rejects_single_view(self):
        with self.assertRaises(ValueError):
            RGBIRSplit()(torch.zeros(1, 3, 64, 64))

    def test_constant_infrared_is_finite(self):
        cues = ThermalPriorExtractor()(torch.ones(2, 3, 64, 96))
        self.assertEqual(len(cues), 4)
        for cue in cues:
            self.assertEqual(cue.shape, (2, 1, 64, 96))
            self.assertTrue(torch.isfinite(cue).all())

    def test_cpcs_threshold_and_shared_retention(self):
        block = CPCS(eps=0.3, k=3.0, tau=1.0, kappa=0.5, dynamic_tau=True, learnable_weights=False)
        pair = torch.rand(2, 2, 8, 9)
        clean, mask = block(pair)
        self.assertEqual(mask.shape, (2, 1, 8, 9))
        torch.testing.assert_close(clean, pair * (0.3 + 0.7 * mask))
        self.assertTrue((clean >= 0.3 * pair).all())
        self.assertTrue((clean <= pair).all())
        score = torch.tensor([[[[0.0, 2.0]]], [[[3.0, 3.0]]]])
        torch.testing.assert_close(block.compute_tau(score).flatten(), torch.tensor([1.5, 3.0]))

    def test_initial_identity(self):
        ir = torch.randn(2, 16, 8, 8)
        visible = torch.randn_like(ir)
        torch.testing.assert_close(R2GAF(16)(ir, torch.randn_like(ir)), ir)
        torch.testing.assert_close(IRCFM(16, 16, beta=0.25)([visible, ir]), ir)

    def test_prior_switches_and_level_bypass(self):
        cfg = read_config(CONFIGS / "irerefnet.yaml")
        cfg["hmtpm"].update(use_gradient=False, use_contrast=False, use_intensity=True)
        block = IRRefinement((16, 32, 64), cfg["hmtpm"], cfg["cpcs"], cfg["r2gaf"])
        calls = []
        for level in (3, 4, 5):
            getattr(block, f"suppress{level}").register_forward_hook(
                lambda module, inputs, output: calls.append(module)
            )
        image = torch.rand(2, 3, 64, 64)
        features = [torch.randn(2, c, s, s) for c, s in [(16, 8), (32, 4), (64, 2)]]
        outputs = block([image, *features])
        self.assertEqual(calls, [block.suppress5])
        self.assertIs(outputs[0], features[0])
        self.assertEqual(outputs[3].count_nonzero().item(), 0)
        for i in range(3):
            self.assertEqual(outputs[i + 3].shape, features[i].shape)
