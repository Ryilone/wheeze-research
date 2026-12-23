"""Check component alignment and the boundary between local and pooled predictions."""

import unittest

import numpy as np
import torch

from wheeze import detector
from wheeze.data import RATE


class DetectorTests(unittest.TestCase):
    def test_subsets_keep_acoustic_views_aligned_without_copying_images(self):
        rng = np.random.default_rng(99)
        signals = [rng.normal(size=RATE) for _ in range(4)]
        full = detector.transform(signals)
        subset = full.take(np.array([True, False, True, True])).take([2, 0])
        np.testing.assert_array_equal(subset.periodic, full.periodic[[3, 0]])
        self.assertEqual(subset.tensor("compressed", "cpu").dtype, torch.float16)
        self.assertEqual(subset.tensor("contrast", "cpu").dtype, torch.float32)
        for name, images in full.images.items():
            self.assertIs(subset.images[name][0], images[3])
            self.assertIs(subset.images[name][1], images[0])
            np.testing.assert_array_equal(subset.tensor(name, "cpu").numpy(), [images[3], images[0]])

    def test_same_blend_regardless_of_available_context(self):
        components = {
            "periodicity": np.array([2.0, -2.0]),
            "contrast": np.array([1.0, -1.0]),
            "compressed": np.array([3.0, 0.0]),
        }
        stems = ["101_1b1_Al_sc_A", "102_1b1_Ar_sc_A"]
        bounds = [(0, 1), (1, 2)]
        local, unrelated = detector.combine(components, stems, bounds)
        np.testing.assert_allclose(local, [2.0, -1.25])
        np.testing.assert_allclose(unrelated, local)
        same_local, pooled = detector.combine(components, [stems[0]] * 2, bounds)
        np.testing.assert_array_equal(same_local, local)
        self.assertLess(pooled[0], local[0])
        self.assertGreater(pooled[1], local[1])
