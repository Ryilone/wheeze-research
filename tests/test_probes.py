"""Synthetic checks only. The scorer below is untrained and has no detection meaning."""

import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import torch

from followup import probes
from wheeze import background, confirm, confirmation, temporal
from wheeze.context import grouping
from wheeze.data import RATE, CycleSet
from wheeze.interference import rms


def example():
    """Two sites with three simultaneous breaths, then one single-site recording."""
    rng = np.random.default_rng(3)
    names = ["901_1b1_Al_mc_X"] * 3 + ["901_1b1_Ar_mc_X"] * 3 + ["902_1b1_Tc_sc_Y"] * 2
    bounds = np.array([(0.036, 1.1), (1.1, 1.9), (1.9, 3.0)] * 2 + [(0.2, 1.0), (1.3, 2.4)])
    signals = [0.7 * rng.standard_normal(round(b * RATE) - round(a * RATE)) for a, b in bounds]
    for x in signals:
        x.flags.writeable = False  # Any in-place change downstream raises an error.
    stems = np.array(names)
    return CycleSet(signals, stems, bounds, np.array([int(s[:3]) for s in names]),
                    np.array([s[-1] for s in names]), np.array([0, 1, 0, 0, 1, 0, 0, 1]),
                    np.zeros(8, int))


def reorder(cycles, order):
    # CycleSet.take accepts masks, not a permutation.
    return CycleSet([cycles.signals[i] for i in order],
                    *(getattr(cycles, key)[order] for key in
                      ("stems", "bounds", "patients", "devices", "y", "crackles")))


def by_name(cycles):
    return {name: values for name, *values in probes.cases(cycles)}


def partition(keys):
    return [[a == b for b in keys] for a in keys]


def scorer():
    """The actual label-free inference path with small, untrained models."""
    torch.manual_seed(0)
    snapshots = [temporal.EventNet().eval()]

    def components(inputs):
        parts = {"periodicity": 4 * inputs.periodic.mean(axis=1).astype(float)}
        for key in ("contrast", "compressed"):
            parts[key] = np.array([10 * abs(x).mean(dtype=float) for x in inputs.images[key]])
        return {**parts, "joint": parts["compressed"]}

    size = len(background.GRID) - 1
    reference = background.Reference(np.full(5, 0.1), 0.0, np.random.default_rng(1).random((size, size)))
    fixed = SimpleNamespace(components=components), snapshots, confirmation.Calibration(snapshots, reference)

    def score(signals, stems, bounds):
        result = confirm._scores(signals, stems, bounds, *fixed)
        return np.stack([result.transfer, result.primary, result.context, result.agreement])

    return score


class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.cycles = example()
        self.cases = by_name(self.cycles)

    def test_conditions_and_groups(self):
        self.assertEqual(list(self.cases), [
            "gain_0.5", "gain_2", "pink_20db", "trim_50ms",
            "tone_150hz_20db", "tone_250hz_20db", "tone_400hz_20db",
            "tone_150hz_10db", "tone_250hz_10db", "tone_400hz_10db", "isolated",
        ])
        expected = [partition(k) for k in grouping(self.cycles.stems, self.cycles.bounds)]
        for name, (signals, stems, bounds) in self.cases.items():
            self.assertEqual(len(signals), len(self.cycles.y))
            if name != "isolated":
                self.assertIs(stems, self.cycles.stems)
                self.assertEqual([partition(k) for k in grouping(stems, bounds)], expected)
            if name != "trim_50ms":
                self.assertIs(bounds, self.cycles.bounds)

    def test_gain_is_unclipped_and_trim_moves_both_edges(self):
        half, double = self.cases["gain_0.5"][0], self.cases["gain_2"][0]
        trimmed, _, bounds = self.cases["trim_50ms"]
        for i, x in enumerate(self.cycles.signals):
            np.testing.assert_array_equal(half[i], x / 2)
            np.testing.assert_array_equal(double[i], x + x)
            np.testing.assert_array_equal(trimmed[i], x[200:-200])
        self.assertGreater(max(abs(x).max() for x in double), 1)
        np.testing.assert_allclose(bounds - self.cycles.bounds, [(0.05, -0.05)] * 8)

    def test_noise_level_and_slope(self):
        for x, noisy in zip(self.cycles.signals, self.cases["pink_20db"][0]):
            self.assertAlmostEqual(20 * np.log10(rms(x) / rms(noisy - x)), 20, places=9)
        power = np.mean([abs(np.fft.rfft(probes.pink(np.full(16000, float(i))))) ** 2
                         for i in range(1, 25)], axis=0)
        f = np.arange(20, 7000)
        slope = np.polyfit(np.log(f), np.log(power[f]), 1)[0]
        self.assertAlmostEqual(slope, -1, delta=0.05)

    def test_tones_change_negatives_only_and_follow_the_recording_clock(self):
        for db in (20, 10):
            for hz in (150, 250, 400):
                changed = self.cases[f"tone_{hz}hz_{db}db"][0]
                for i, x in enumerate(self.cycles.signals):
                    if self.cycles.y[i]:
                        self.assertIs(changed[i], x)
                        continue
                    added = changed[i] - x
                    self.assertAlmostEqual(20 * np.log10(rms(x) / rms(added)), db, places=9)
                    start = round(self.cycles.bounds[i, 0] * RATE)
                    wave = np.sin(2 * np.pi * hz * np.arange(start, start + len(x)) / RATE)
                    np.testing.assert_allclose(added / rms(added), wave / rms(wave), atol=1e-9)

    def test_order_names_and_other_sessions_do_not_change_waveforms(self):
        order = np.random.default_rng(4).permutation(8)
        shuffled = by_name(reorder(self.cycles, order))
        renamed = by_name(replace(self.cycles, stems=np.char.replace(self.cycles.stems, "1b1", "7z9")))
        alone = by_name(self.cycles.take(self.cycles.patients == 902))
        for name, (signals, _, _) in self.cases.items():
            for i, j in enumerate(order):
                np.testing.assert_array_equal(shuffled[name][0][i], signals[j])
            for i, x in enumerate(signals):
                np.testing.assert_array_equal(renamed[name][0][i], x)
            for i in (0, 1):
                np.testing.assert_array_equal(alone[name][0][i], signals[6 + i])

    def test_silence_stays_silent_and_invalid_inputs_raise(self):
        silent = replace(self.cycles, signals=[np.zeros_like(x) for x in self.cycles.signals])
        self.assertFalse(any(x.any() for signals, _, _ in by_name(silent).values() for x in signals))
        for change in ({"signals": [x[:400] for x in self.cycles.signals]},
                       {"signals": [x * np.nan for x in self.cycles.signals]},
                       {"signals": self.cycles.signals[1:]},
                       {"y": np.full(8, -1)}):
            with self.assertRaises(ValueError):
                next(probes.cases(replace(self.cycles, **change)))

    def test_pipeline_recomputes_every_condition_and_isolation_removes_context(self):
        score = scorer()
        clean = score(self.cycles.signals, self.cycles.stems, self.cycles.bounds)
        results = {name: score(*values) for name, values in self.cases.items()}
        for name, result in results.items():
            self.assertTrue(np.isfinite(result).all())
            if name.startswith("gain"):
                np.testing.assert_allclose(result, clean, atol=1e-3)
            else:
                self.assertGreater(abs(result - clean).max(), 1e-3)

        signals, stems, bounds = self.cases["isolated"]
        for keys in (stems, *grouping(stems, bounds)):
            self.assertEqual(len(set(keys)), len(stems))
        self.assertEqual([s.split("_")[::2] for s in stems],
                         [s.split("_")[::2] for s in self.cycles.stems])
        alone = np.hstack([score([x], self.cycles.stems[[i]], bounds[[i]])
                           for i, x in enumerate(signals)])
        np.testing.assert_allclose(results["isolated"], alone, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
