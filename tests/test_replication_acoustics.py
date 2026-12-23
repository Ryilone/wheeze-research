"""Synthetic checks of the event images and descriptors. No recordings are read."""

import unittest

import numpy as np

from replication.acoustics import BINS, HOP, HZ, SCALE, STEPS, WINDOW, profiles, view
from wheeze.data import RATE

IMAGE = (5, BINS, STEPS)
BIN_HZ = RATE / WINDOW
CENTROID, SHARE_TRACK, PROMINENCE_TRACK = 2, 44, 45


def tone(hz, seconds=1.0):
    return np.sin(2 * np.pi * hz * np.arange(round(seconds * RATE)) / RATE)


def noise(size=RATE, seed=0):
    return np.random.default_rng(seed).normal(size=size)


def coherence(image):
    """Undo the display scaling of the coherence channel."""
    return image[2] / SCALE / 2.5 + .55


def means(image):
    """The time averages of the 48 measurements of one event."""
    return profiles(image[None])[0, :48]


class ViewTests(unittest.TestCase):
    def test_shape_and_type_do_not_depend_on_duration(self):
        for size in (WINDOW, WINDOW + 1, RATE // 2, 3 * RATE):
            with self.subTest(size=size):
                image = view(noise(size))
                self.assertEqual(image.shape, IMAGE)
                self.assertEqual(image.dtype, np.int8)
                self.assertLessEqual(np.abs(image.astype(int)).max(), 5 * SCALE)

    def test_events_shorter_than_one_window(self):
        for size in (1, 2, HOP - 1, HOP, HOP + 1, WINDOW // 2, WINDOW - 1):
            with self.subTest(size=size):
                image = view(noise(size))
                self.assertEqual(image.shape, IMAGE)
                self.assertTrue(np.isfinite(profiles(image[None])).all())

    def test_silence_is_flat_finite_and_not_coherent(self):
        for size in (1, HOP, RATE):
            with self.subTest(size=size):
                image = view(np.zeros(size))
                # Every channel is constant, with the level at its lower limit.
                np.testing.assert_array_equal(np.ptp(image, axis=(1, 2)), 0)
                self.assertEqual(image[0, 0, 0], -5 * SCALE)
                np.testing.assert_allclose(coherence(image), 0, atol=.01)
                self.assertTrue(np.isfinite(profiles(image[None])).all())

    def test_gain_polarity_and_offset_change_at_most_one_level(self):
        x = noise()
        reference = view(x).astype(int)
        for name, changed in (("quiet", .01 * x), ("loud", 100 * x),
                              ("inverted", -x), ("offset", x + .5)):
            with self.subTest(name):
                self.assertLessEqual(np.abs(view(changed) - reference).max(), 1)

    def test_constant_offset_is_silence(self):
        silent = view(np.zeros(RATE))
        for level in (.1, .2, -.7):
            np.testing.assert_array_equal(view(np.full(RATE, level)), silent)

    def test_tone_ridge_follows_its_frequency(self):
        for hz in (200, 300, 600, 800):
            with self.subTest(hz=hz):
                ridge = HZ[view(tone(hz))[0].argmax(axis=0)]
                self.assertEqual(np.median(ridge), hz)
                self.assertLessEqual(np.abs(ridge - hz).max(), BIN_HZ)

    def test_time_axis_preserves_order_and_relative_position(self):
        for seconds in (.5, 2.0):
            with self.subTest(seconds=seconds):
                x = np.concatenate([tone(300, seconds / 2), tone(600, seconds / 2)])
                ridge = HZ[view(x)[0].argmax(axis=0)]
                # Leave out the middle, where windows contain both tones.
                self.assertLessEqual(np.abs(ridge[:STEPS // 3] - 300).max(), BIN_HZ)
                self.assertLessEqual(np.abs(ridge[-STEPS // 3:] - 600).max(), BIN_HZ)

    def test_sustained_tone_is_more_coherent_than_noise(self):
        row = int(np.argmin(np.abs(HZ - 400)))
        self.assertGreater(coherence(view(tone(400)))[row].mean(), .95)
        self.assertLess(coherence(view(noise())).mean(), .7)

    def test_input_is_not_modified(self):
        x = noise().astype(np.float32) + 1
        before = x.copy()
        view(x)
        np.testing.assert_array_equal(x, before)

    def test_invalid_waveforms(self):
        cases = {"empty": [], "scalar": 1.0, "stereo": np.zeros((2, WINDOW)),
                 "nan": [0, np.nan, 0], "inf": [0, np.inf, 0], "-inf": [0, -np.inf, 0],
                 "overflow": [0, 1e38], "complex": [1j]}
        for name, x in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                view(x)


class ProfileTests(unittest.TestCase):
    def test_shape_and_finite_values(self):
        table = profiles(np.stack([view(tone(300)), view(noise()), view(np.zeros(RATE))]))
        self.assertEqual(table.shape, (3, 288))
        self.assertTrue(np.isfinite(table).all())

    def test_pitch_descriptors_follow_a_tone(self):
        for hz in (200, 300, 600, 800):
            with self.subTest(hz=hz):
                values = means(view(tone(hz)))
                self.assertAlmostEqual(values[CENTROID], hz, delta=BIN_HZ / 2)
                for track in (SHARE_TRACK, PROMINENCE_TRACK):
                    self.assertAlmostEqual(values[track], (hz - HZ[0]) / BIN_HZ, delta=.5)

    def test_batching_preserves_values_and_order(self):
        # Production works in blocks of 96: cover a full block and both sides of it.
        images = np.stack([view(tone(150 + 5 * i, .2) + .1 * noise(RATE // 5, i))
                           for i in range(97)])
        single = np.vstack([profiles(image[None]) for image in images])
        self.assertEqual(len(np.unique(single, axis=0)), len(images))
        for size in (95, 96, 97):
            with self.subTest(size=size):
                np.testing.assert_allclose(profiles(images[:size]), single[:size],
                                           rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(profiles(images[::-1]), single[::-1],
                                   rtol=1e-10, atol=1e-10)

    def test_invalid_image_batches(self):
        with self.assertRaises(ValueError):
            profiles(np.full((1, *IMAGE), np.nan))
        for shape in ((0, *IMAGE), IMAGE, (1, 4, BINS, STEPS), (1, 5, STEPS, BINS)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                profiles(np.zeros(shape, dtype=np.int8))


if __name__ == "__main__":
    unittest.main()
