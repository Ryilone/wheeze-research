"""Synthetic checks for recording background and label-free session scoring."""

import unittest

import numpy as np

from wheeze.data import RATE
from wheeze.evidence import combine, quiet_rates, recording_bounds, stages


LEFT, RIGHT = "101_1b1_Al_mc_A", "101_1b1_Ar_mc_A"


def parts(*values):
    return {name: np.array(values, dtype=float)
            for name in ("periodicity", "contrast", "compressed", "joint")}


class EvidenceTests(unittest.TestCase):
    def test_one_disagreeing_view_caps_the_score_without_peer_support(self):
        views = parts(8)
        views["periodicity"][0] = -4
        local, combined = combine(views, [LEFT], [(0, 1)], [0])
        self.assertGreater(local[0], 4)
        self.assertAlmostEqual(combined[0], -2)

    def test_quiet_rate_is_shared_only_within_each_recording(self):
        # Silence and a narrow tone form the quieter half on the left.
        noise = np.random.default_rng(13).normal(size=RATE)
        tone = np.sin(2 * np.pi * 625 * np.arange(RATE) / RATE)
        signals = [np.zeros(RATE), np.zeros(7), tone, noise, noise]
        stems = [LEFT, RIGHT, LEFT, LEFT, LEFT]
        rates = quiet_rates(signals, stems)
        self.assertTrue(0 < rates[0] <= 1)
        np.testing.assert_array_equal(rates, [rates[0], 0, rates[0], rates[0], rates[0]])
        np.testing.assert_array_equal(quiet_rates(signals, stems), rates)
        np.testing.assert_allclose(
            quiet_rates([-x / 4 for x in signals[::-1]], stems[::-1]), rates[::-1], atol=1e-6
        )
        # Leave the louder half unchanged. The quiet frames now contain no tones.
        signals[2] = np.zeros(RATE)
        np.testing.assert_array_equal(quiet_rates(signals, stems), np.zeros(len(stems)))

    def test_only_exact_multichannel_matches_affect_simultaneous_pooling(self):
        def pair(mode, second):
            stems = [s.replace("_mc_", f"_{mode}_") for s in (LEFT, RIGHT)]
            return combine(parts(6, 6), stems, [(1, 2), second], [0, 0])

        single = pair("sc", (1, 2))
        np.testing.assert_allclose(pair("sc", (2, 3)), single)
        for shifted in [(1.000001, 2), (1, 2.000001)]:
            np.testing.assert_allclose(pair("mc", shifted), single)
        local, synced = pair("mc", (1, 2))
        np.testing.assert_array_equal(local, single[0])
        self.assertFalse(np.allclose(synced, single[1]))
        solo = combine(parts(6), [LEFT], [(1, 2)], [0])[1]
        self.assertTrue(np.all(synced > solo))
        self.assertAlmostEqual(synced[0], synced[1])

    def test_additional_support_needs_agreement_at_both_target_and_peer(self):
        def credit(a, b):
            views = parts(7, 7)
            views["periodicity"][:] = a, b
            _, before, after = stages(views, [LEFT, LEFT], [(0, 1), (1, 2)], [0, 0])
            return after[0] - before[0]

        self.assertGreater(credit(7, 7), 1)
        self.assertLess(credit(-5, 7), 0.001)
        self.assertLess(credit(7, -5), 0.001)
        _, before, after = stages(parts(7), [LEFT], [(0, 1)], [0])
        np.testing.assert_array_equal(before, after)

    def test_missing_peer_ranges_equal_exhaustive_whole_recording_omissions(self):
        stems = np.array([LEFT, LEFT, RIGHT, "101_1b1_Tc_mc_A",
                          "102_1b1_Al_sc_A", "102_1b1_Ar_sc_A", "103_1b1_Ar_sc_A"])
        bounds = np.array([(0, 1), (1, 2)] + [(0, 1)] * 5)
        quiet = np.arange(len(stems)) / 100
        views = parts(4, 7, -3, 5, 6, -2, 9)

        def predict(mask):
            subset = {k: v[mask] for k, v in views.items()}
            return combine(subset, stems[mask], bounds[mask], quiet[mask])[1]

        full = predict(np.ones(len(stems), bool))
        lower, upper = recording_bounds(views, stems, bounds, quiet, full)
        expected = [full]
        for recording in np.unique(stems):
            keep = stems != recording
            candidate = full.copy()
            candidate[keep] = predict(keep)
            expected.append(candidate)
        np.testing.assert_allclose(lower, np.min(expected, axis=0))
        np.testing.assert_allclose(upper, np.max(expected, axis=0))
        self.assertEqual(upper[-1], lower[-1])
        self.assertTrue(np.any(upper > lower))

    def test_unrelated_sessions_cannot_change_a_cycle(self):
        alone = combine(parts(2), [LEFT], [(0, 1)], [0])
        for other in ("102_1b1_Ar_mc_A", "101_1b2_Ar_mc_A", "101_1b1_Ar_mc_B", "101_1b1_Ar_sc_A"):
            with self.subTest(other=other):
                together = combine(parts(2, 9), [LEFT, other], [(0, 1)] * 2, [0, 0.5])
                np.testing.assert_allclose(np.array(together)[:, :1], alone)

    def test_context_uses_grouping_and_background_but_no_labels_or_row_order(self):
        views = parts(5, -1, 3)
        views["joint"] = np.array([3, 1, 4])
        stems = np.array([LEFT, LEFT, RIGHT])
        bounds = np.array([(0, 1), (1, 2), (0, 1)])
        quiet = np.array([0, 0, 0.2])
        expected = combine(views, stems, bounds, quiet)
        np.testing.assert_array_equal(combine(views, stems, bounds, quiet), expected)
        order = [2, 0, 1]
        shuffled = {k: v[order] for k, v in views.items()}
        renamed = np.char.replace(stems[order], "101", "202")
        actual = combine(shuffled, renamed, bounds[order] + 3, quiet[order])
        np.testing.assert_allclose(actual, np.array(expected)[:, order])
        local, clean = combine(views, stems, bounds, np.zeros(3))
        np.testing.assert_array_equal(local, expected[0])
        self.assertTrue(np.any(clean > expected[1]))

    def test_rejects_invalid_waveforms_and_misaligned_or_nonfinite_inputs(self):
        for bad in ([], [[1, 2]], [np.nan], [np.inf]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                quiet_rates([bad], [LEFT])
        with self.assertRaises(ValueError):
            quiet_rates([], [])
        with self.assertRaises(ValueError):
            quiet_rates([[0]], [LEFT, RIGHT])
        for quiet in ([], [-0.1], [1.1], [np.nan], [[0]]):
            with self.subTest(quiet=quiet), self.assertRaises(ValueError):
                combine(parts(1), [LEFT], [(0, 1)], quiet)
        for key in parts(1):
            with self.subTest(key=key), self.assertRaises(ValueError):
                combine({**parts(1), key: [np.inf]}, [LEFT], [(0, 1)], [0])
        with self.assertRaises(ValueError):
            combine(parts(1), [LEFT], [], [0])
        for interval in [(0, np.inf), (np.nan, 2), (2, 1), (1, 1), (-1, 0), (0, 1, 2)]:
            with self.subTest(interval=interval), self.assertRaises(ValueError):
                combine(parts(1), [LEFT], [interval], [0])
        with self.assertRaises(ValueError):
            combine(parts(1, 2), [LEFT], [(0, 1)], [0])
        with self.assertRaises(ValueError):
            combine(parts(), [], [], [])
