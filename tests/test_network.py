import unittest

import numpy as np
import torch

from wheeze import network, spectrogram
from wheeze.data import RATE


class SpectrogramTests(unittest.TestCase):
    def test_fixed_grid_is_gain_invariant(self):
        noise = np.random.default_rng(80).normal(size=RATE)
        for view, channels, steps in [(spectrogram.contrast, 2, 160),
                                      (spectrogram.compressed, 3, 224)]:
            with self.subTest(view=view.__name__):
                image = view(noise)
                self.assertEqual(image.shape, (channels, 96, steps))
                np.testing.assert_allclose(image, view(noise * 0.125), atol=1e-5)
                self.assertTrue(np.isfinite(view(np.zeros(RATE))).all())
                self.assertTrue(np.isfinite(view(noise[:5])).all())

    def test_short_cycles_are_centered_and_long_cycles_include_the_tail(self):
        short = np.random.default_rng(5).normal(size=RATE)
        image = spectrogram.compressed(short)
        n_frames = len(short) // 60 + 1
        left = (224 - n_frames) // 2
        self.assertTrue((image[..., :left] == 0).all())
        self.assertTrue((image[..., left + n_frames:] == 0).all())
        self.assertTrue(image[..., left:left + n_frames].any())
        long = np.zeros(8 * RATE)
        background = spectrogram.compressed(long)
        long[-RATE:] = short
        changed = spectrogram.compressed(long)
        self.assertEqual(changed.shape, (3, 96, 224))
        self.assertFalse(np.array_equal(background[..., -1], changed[..., -1]))

    def test_malformed_inputs_fail(self):
        for view in [spectrogram.contrast, spectrogram.compressed]:
            for bad in [np.array([]), np.zeros((2, 2)), np.array([np.inf])]:
                with self.subTest(view=view.__name__, shape=bad.shape):
                    with self.assertRaises(ValueError):
                        view(bad)


class NetworkTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        rng = np.random.default_rng(19)
        self.x = torch.from_numpy(rng.normal(size=(6, 3, 32, 48)).astype(np.float32))
        self.y = np.array([0, 1, 0, 0, 0, 1])

    def test_repeatability_frozen_inference_and_time_reversal(self):
        recipe = network.RECIPES["compressed"]
        models = network.fit(self.x, self.y, recipe)
        self.assertEqual(len(models), 7)
        self.assertTrue(all(not model.training for model in models))
        self.assertFalse(any(p.requires_grad for model in models for p in model.parameters()))
        scores = network.predict(models, self.x)
        self.assertEqual(scores.shape, (6,))
        self.assertTrue(np.isfinite(scores).all())
        np.testing.assert_array_equal(scores, network.predict(models, self.x.flip(-1)))
        again = network.fit(self.x, self.y, recipe)
        np.testing.assert_allclose(scores, network.predict(again, self.x), atol=1e-6)

    def test_requires_both_training_classes(self):
        with self.assertRaises(ValueError):
            network.fit(self.x, np.zeros(6), network.RECIPES["compressed"])

    def test_joint_fitting_respects_the_seed_and_auxiliary_labels(self):
        recipe = network.RECIPES["compressed"]
        def predict(extra_labels):
            model = network.fit(self.x, self.y, recipe, supplement=(self.x, extra_labels))
            return network.predict(model, self.x)

        scores = predict(self.y)
        np.testing.assert_allclose(scores, predict(self.y), atol=1e-6)
        self.assertFalse(np.allclose(scores, predict(1 - self.y)))
        for extra in [(self.x[:3], self.y), (self.x[:, :1], self.y), (self.x, self.y * 0)]:
            with self.assertRaisesRegex(ValueError, "auxiliary"):
                network.fit(self.x, self.y, recipe, supplement=extra)
