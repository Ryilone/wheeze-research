"""Generated controls are paired across conditions, channels and levels."""

import unittest

import numpy as np

from wheeze import context, interference
from wheeze.data import RATE


class InterferenceTests(unittest.TestCase):
    def test_single_site_and_simultaneous_sessions_are_separate(self):
        kind, db, signals, stems, bounds = next(interference.cases())
        self.assertEqual((kind, db), ("clean", None))
        sessions, peers = context.grouping(stems, bounds)
        self.assertEqual(len(set(sessions)), 2 * interference.SESSIONS)
        self.assertEqual(len(signals), 3 * interference.CYCLES * interference.SESSIONS)
        for i in range(0, len(signals), 3):
            self.assertEqual(peers[i], peers[i + 1])
            self.assertNotEqual(peers[i], peers[i + 2])
            self.assertEqual(len(signals[i]), 3 * RATE)
            np.testing.assert_array_equal(signals[i], signals[i + 2])
            self.assertFalse(np.array_equal(signals[i], signals[i + 1]))
            self.assertTrue(np.isfinite(signals[i]).all())

    def test_altering_the_level_changes_only_the_interferer_gain(self):
        clean = interference.cycle("clean", None, 4, 1)
        for kind in interference.KINDS[1:]:
            low = interference.cycle(kind, -6, 4, 1)
            high = interference.cycle(kind, 0, 4, 1)
            for j in (0, 1):
                np.testing.assert_allclose(low[j] - clean[j],
                                           (high[j] - clean[j]) * 10 ** (-6 / 20), atol=1e-12)
                self.assertGreater(interference.rms(low[j] - clean[j]), 0.001)
                np.testing.assert_array_equal(low[j], interference.cycle(kind, -6, 4, 1)[j])

    def test_noise_and_tonal_controls_have_different_spectra(self):
        def largest_share(kind):
            x, active = interference.source(np.random.default_rng(41), kind)
            power = np.abs(np.fft.rfft(x[active])) ** 2
            return power.max() / power.sum()

        self.assertLess(largest_share("breath"), 0.02)
        self.assertGreater(largest_share("fan"), 0.20)
        self.assertLess(largest_share("drift"), largest_share("fan"))
        with self.assertRaises(ValueError):
            interference.source(np.random.default_rng(0), "bad")

    def test_measure_calls_without_creating_labels(self):
        seen = []

        def predict(signals, stems, bounds):
            seen.append(len(signals))
            return {"only_left": np.char.find(stems, "_L_") >= 0}

        report = interference.evaluate(predict)
        self.assertEqual(len(seen), 1 + (len(interference.KINDS) - 1) * len(interference.LEVELS))
        n = interference.CYCLES * interference.SESSIONS
        for row in report["conditions"]:
            self.assertEqual(row["paired"], {"inputs": 2 * n, "calls": {"only_left": n}})
            self.assertEqual(row["single"], {"inputs": n, "calls": {"only_left": n}})
