import unittest

import numpy as np

from wheeze.data import RATE
from wheeze.periodicity import features, fit


class PeriodicityTests(unittest.TestCase):
    def test_only_training_rows_normalize_the_logit(self):
        x = np.random.default_rng(1).normal(size=(40, 54))
        model = fit(x, np.arange(40) % 2)
        train = model.scores(x)
        self.assertAlmostEqual(train.mean(), -1.5)
        self.assertAlmostEqual(train.std(), 2.8)
        probe = np.full((1, 54), 0.3)
        batch = np.vstack([probe, np.full((8, 54), 100)])
        self.assertAlmostEqual(model.scores(probe)[0], model.scores(batch)[0])

    def test_no_variation_gives_finite_constant_evidence(self):
        x = np.ones((8, 54))
        model = fit(x, np.arange(8) % 2)
        np.testing.assert_allclose(model.scores(x), -1.5)

    def test_gain_invariance_and_output_size(self):
        x = np.random.default_rng(13).normal(size=RATE)
        result = features(x)
        self.assertEqual(result.shape, (54,))
        np.testing.assert_allclose(features(x * 0.02), result, atol=1e-5)

    def test_invalid_signals(self):
        for bad in (np.zeros(0), np.zeros((20, 2)), np.array([np.nan])):
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                features(bad)

    def test_silence_and_short_inputs_stay_finite(self):
        for n in (1, 320, RATE):
            with self.subTest(length=n):
                self.assertTrue(np.isfinite(features(np.zeros(n))).all())

    def test_sustained_tone_raises_peak_in_every_bank(self):
        t = np.arange(2 * RATE) / RATE
        noise = np.random.default_rng(20).normal(0, 0.05, len(t))
        tone = np.sin(2 * np.pi * 350 * t) * ((t > 0.75) & (t < 1.45))
        self.assertTrue(np.all(features(tone + noise)[::18] > features(noise)[::18]))
