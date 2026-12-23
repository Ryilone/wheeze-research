import unittest

import numpy as np

from wheeze import event_images as images
from wheeze.data import RATE


class EventImageTests(unittest.TestCase):
    def test_recording_gain_and_unrelated_segments_do_not_change_images(self):
        rng = np.random.default_rng(41)
        a, b = rng.normal(size=RATE), rng.normal(size=2 * RATE)
        original = images.transform([a, b], ["one", "one"])
        mixed = images.transform([b, 100 * a, a], ["one", "two", "one"])
        scaled = images.transform([a / 8, b / 8], ["one", "one"])
        for other in (mixed.take([2, 0]), scaled):
            np.testing.assert_array_equal(other.edges, original.edges)
            self.assertTrue(np.array_equal(other.pixels, original.pixels))

    def test_short_inputs_center_pixels_and_exclude_padding_from_sample_map(self):
        for size in (1, RATE + 63):
            with self.subTest(size=size):
                result = images.transform([np.zeros(size)], ["a"])
                self.assertEqual(result.pixels.shape, (1, *images.SHAPE))
                self.assertEqual(result.pixels.dtype, np.int8)
                active = result.pixels[0].any(axis=(0, 1))
                frames = size // images.HOP + 1
                start = (images.STEPS - frames) // 2
                positions = np.arange(start, start + frames)
                np.testing.assert_array_equal(np.flatnonzero(active), positions)
                expected = active.reshape(images.CELLS, images.STRIDE).any(axis=1)
                np.testing.assert_array_equal(result.valid[0], expected)
                widths = np.diff(result.edges[0])
                self.assertTrue((widths >= 0).all())
                self.assertEqual((result.edges[0, 0], widths.sum()), (0, size))

    def test_long_input_retains_both_ends_and_covers_every_sample(self):
        signal = np.zeros(8 * RATE + 137)
        signal[:2] = signal[-2:] = [1, -1]
        result = images.transform([signal, np.zeros_like(signal)], ["a", "b"])
        self.assertTrue(result.valid.all())
        self.assertEqual((result.edges[0, 0], result.edges[0, -1]), (0, len(signal)))
        changed = (result.pixels[0] != result.pixels[1]).any(axis=(0, 1))
        self.assertTrue(changed[0] and changed[-1])
        self.assertFalse(changed[images.STEPS // 2])

    def test_rejects_missing_names_and_invalid_waveforms(self):
        for signals in ([], [np.ones(3)]):
            with self.assertRaises(ValueError):
                images.transform(signals, [])
        for bad in (np.array([]), np.ones((3, 2)), np.array([np.nan]), np.array([np.inf])):
            with self.assertRaises(ValueError):
                images.transform([bad], ["a"])
