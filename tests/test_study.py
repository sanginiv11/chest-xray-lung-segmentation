import unittest

import numpy as np
import torch

from lung.data import MODES, SIZE, preprocess, split
from lung.model import UNet
from lung.train import fit, metrics


class StudyTests(unittest.TestCase):
    def test_split(self):
        names = [f"MCUCXR_{i:04d}_{i % 2}.png" for i in range(138)]
        parts = split(names)
        self.assertEqual(parts, split(names))
        self.assertEqual(list(map(len, parts.values())), [96, 21, 21])
        self.assertCountEqual(sum(parts.values(), []), names)
        with self.assertRaises(ValueError):
            split(names + names[:1])

    def test_modes(self):
        for mode in MODES:
            x = preprocess(np.zeros((128, 160), np.uint8), mode)
            self.assertEqual(tuple(x.shape), (1, SIZE, SIZE))
            self.assertTrue(torch.isfinite(x).all())
            self.assertTrue(0 <= x.min() <= x.max() <= 1)

    def test_overlap(self):
        a = np.eye(5)
        self.assertEqual(metrics(a, a)["hd95_px"], 0)
        self.assertEqual(metrics(a, a)["dice"], 1)
        self.assertAlmostEqual(metrics(a, np.ones_like(a))["iou"], 0.2)
        self.assertIsNone(metrics(a * 0, a)["hd95_px"])

    def test_training(self):
        torch.set_num_threads(1)
        x = torch.rand(2, 1, 32, 32)
        pair = x, (x > 0.5).float()
        for attention in (True, False):
            model = UNet(attention)
            epoch, log = fit(model, pair, pair, 1, 42)
            self.assertEqual(epoch, 1)
            self.assertEqual(model(x).shape, x.shape)
            self.assertTrue(np.isfinite(log[0]["loss"]))

    def test_paired_contrasts(self):
        from lung.report import contrasts

        scores = {
            f"{model}_{mode}": np.array([0.3, 0.6]) + (0.1 if mode != "raw" else 0)
            for model in ("unet", "attention")
            for mode in MODES
        }
        results = list(contrasts(scores))
        self.assertEqual(len(results), 4)
        for row in results:
            self.assertAlmostEqual(row["lower"], 0.1)
            self.assertAlmostEqual(row["upper"], 0.1)
