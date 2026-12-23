"""Test recording-wide acoustic offsets and independence across patients."""

import unittest

import numpy as np

from wheeze import background, evidence


class BackgroundTests(unittest.TestCase):
    def setUp(self):
        self.stems = np.repeat(["1_1_A_sc_m", "2_1_A_sc_m"], 7)
        self.bounds = np.tile(np.column_stack([np.arange(7), np.arange(1, 8)]), (2, 1))
        rng = np.random.default_rng(716)
        x = rng.normal(size=(400, 5))
        local = x[:, 0] * 0.8 + rng.normal(size=len(x)) * 0.04
        self.fit = background.Reference.fit(local, x)

    def test_positive_and_negative_recording_shifts_are_distinct(self):
        acoustic = np.zeros((14, 5))
        local = np.repeat([2.5, -2.5], 7)
        z = self.fit.shift(local, acoustic, self.stems, self.bounds)
        self.assertGreater(z[0], 1.5)
        self.assertLess(z[7], -1.5)
        np.testing.assert_allclose(z, np.repeat(z[::7], 7))
        local[:7] = 0
        changed = self.fit.shift(local, acoustic, self.stems, self.bounds)
        np.testing.assert_allclose(z[7:], changed[7:])
        self.assertLess(abs(changed[0]), 0.1)

    def test_many_identical_observations_cannot_increase_weight_indefinitely(self):
        likelihood = np.linspace(-1, 0, len(background.SHIFTS))
        self.assertAlmostEqual(background.PRIOR.sum(), 1)
        def estimate(n):
            return background._estimate(np.tile(likelihood, (n, 1)), ["file"] * n)[0]
        self.assertGreater(estimate(5), estimate(1))
        self.assertAlmostEqual(estimate(5), estimate(70))

    def test_correction_reverses_a_common_offset_on_all_branches(self):
        rng = np.random.default_rng(12)
        parts = {k: rng.normal(size=14) for k in ("compressed", "contrast", "periodicity", "joint")}
        shift = np.repeat([1.0, -2.0], 7)
        changed = {k: v + shift for k, v in parts.items()}
        changed["joint"] = parts["joint"] + shift / evidence.JOINT_SCALE
        quiet = np.zeros(14)
        bounded = evidence.stages(parts, self.stems, self.bounds, quiet)[1]
        actual = background.corrected(changed, quiet, self.stems, self.bounds, shift)
        np.testing.assert_allclose(actual, bounded)
        with self.assertRaises(ValueError):
            background.corrected(changed, quiet, self.stems, self.bounds, shift[:-1])

    def test_reference_keeps_external_logits_and_rejects_incomplete_inputs(self):
        x, h, z = np.ones((3, 54)), np.zeros(3), np.arange(3)
        features = background.features(x, h, z)
        self.assertEqual(features.shape, (3, 5))
        np.testing.assert_array_equal(features[:, -1], z)
        for bad in ((x, h + 2, z), (x, h, z + np.nan), (x, h[:, None], z[:, None]), (x, h, z[1:])):
            with self.assertRaises(ValueError):
                background.features(*bad)
        for invalid in (features[1:], features * np.nan, z, features[:, :0]):
            with self.assertRaises(ValueError):
                background.Reference.fit(z, invalid)
        with self.assertRaisesRegex(ValueError, "grid"):
            background._density(np.array([100]), np.array([100]))
        with self.assertRaisesRegex(ValueError, "matching"):
            self.fit.shift(z, features, self.stems, self.bounds)
