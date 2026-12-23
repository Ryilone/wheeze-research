"""Exercise the research decisions on synthetic data. No recordings or model fits."""

from types import SimpleNamespace
import unittest

import numpy as np

from followup import acoustics, channel, rules, selection
from wheeze.confirmation import Scores


def sample(transfer, timed, support, ridge=None):
    scores = Scores(np.array(transfer, float), np.array(timed, float),
                    *[np.zeros(len(timed)) for _ in range(4)])
    return acoustics.Evidence(scores, np.array(support), scores.primary, ridge)


class AcousticMeasures(unittest.TestCase):
    def test_same_time_agreement_ignores_padding(self):
        a = np.array([[0.0, 4.0, 2e6], [0.0, 4.0, -2e6]])
        mask = np.array([[True, True, False]] * 2)
        aligned = acoustics.agreement(a, a, mask)
        shifted = acoustics.agreement(a, a[:, [1, 0, 2]], mask)
        self.assertTrue((aligned > shifted).all())
        self.assertEqual(aligned[0], aligned[1])
        self.assertTrue((acoustics.agreement(a, a * np.nan, mask) < -30).all())
        with self.assertRaises(ValueError):
            acoustics.agreement(a, a, np.zeros_like(mask))

    def test_glide_is_stronger_than_silence_or_a_constant_tone(self):
        t = np.arange(8_000) / 4_000
        glide = np.sin(2 * np.pi * (320 * t + 75 * t ** 2)) * ((t > 0.5) & (t < 1.2))
        constant = np.sin(2 * np.pi * 250 * t)
        self.assertGreater(acoustics.ridge(glide), 0.7)
        self.assertLess(acoustics.ridge(constant), 0.7)
        self.assertEqual(acoustics.ridge(np.zeros_like(t)), 0)
        self.assertEqual(acoustics.ridge(glide[2500:3300]), 0)
        with self.assertRaises(ValueError):
            acoustics.ridge(np.full(512, np.nan))

    def test_simultaneous_sites_cannot_count_as_other_breaths(self):
        x = np.random.default_rng(0).random((3, 24, 4))
        z = np.ones((3, 4, 48))
        valid = np.ones((3, 48), bool)
        stems = ["100_x_L_mc_D", "100_x_R_mc_D", "101_x_L_mc_D"]
        bounds = np.array([[0.0, 1.0]] * 3)
        np.testing.assert_array_equal(acoustics.recurrence(x, z, valid, stems, bounds), 0)

    def test_channel_preserves_all_cycle_boundaries_and_recordings(self):
        signals = list(np.random.default_rng(42).normal(size=(3, 4000)) * 0.02)
        x = SimpleNamespace(signals=signals, stems=np.array(["a", "a", "b"]),
                            bounds=np.array([[0, 1], [1, 2], [0, 1]]))
        for name in ("combined", "degraded"):
            parts = channel.altered(x, name)
            self.assertEqual([len(s) for s in parts], [4000] * 3)
            self.assertTrue(np.isfinite(parts).all())
            whole = np.concatenate(signals[:2]).astype("f")
            np.testing.assert_array_equal(np.concatenate(parts[:2]), channel.transform(whole, name, 0))
            np.testing.assert_array_equal(parts[2], channel.transform(signals[2].astype("f"), name, 1))
        x.bounds[1] = [2, 3]
        with self.assertRaises(ValueError):
            channel.altered(x, "combined")


class Calibration(unittest.TestCase):
    def test_corroboration_needs_both_inputs_and_preserves_timed_calls(self):
        row = sample([-4, -1, -1.01, -1], [0, -2, -2, -2], [-4, -1, -1, -1.01])
        base = {"primary": 0, "transfer_primary": 0}
        values = rules.rescue_score(row, base, rules.NOMINATED["crossdomain"])
        np.testing.assert_array_equal(values >= 0, [True, True, False, False])
        for policy, desired in (("never", [1, 0, 0, 0]), ("always", [1, 1, 0, 1])):
            override = {"support": policy, "allowance": 1}
            np.testing.assert_array_equal(rules.rescue_score(row, base, override) >= 0, desired)

    def test_one_setting_even_when_ties_and_extreme_scores(self):
        y = np.array([1, 1, 0, 0])
        r = sample([1, 1, -4, -4], [1, 1, -4, -4], [0, 0, 0, 0])
        first = rules.choose_rescue([r] * 5, {"primary": 0, "transfer_primary": 0}, y, np.arange(4))
        self.assertEqual(first, {"allowance": 0.0, "support": -4.0})
        self.assertEqual(len(rules.RESCUE_GRID), 65)

    def test_ridge_uses_the_weakest_assignment_and_returns_no_empty_rule(self):
        scores = np.array([[2.0, 4.0, 0.0], [3.0, 4.0, 3.0]])
        y = np.array([1, 1, 0])
        purity = np.array([0.8, 0.8, 0.65])
        best = rules.choose_ridge(scores, y, purity)
        self.assertEqual(best, {"primary": -1.0, "purity": 0.7})
        self.assertEqual(rules.choose_ridge(scores, y), {"primary": 3.25, "purity": None})
        self.assertIsNone(rules.choose_ridge(scores, y, np.zeros(3)))
        self.assertIsNone(rules.choose_ridge(np.ones_like(scores), y))

    def test_margin_is_paired_across_fits(self):
        scores = np.array([[1.5] + [6.0] * 5, [1.8] + [5.0] * 5, [1.0] + [7.0] * 5])
        y = np.array([0] + [1] * 5)
        self.assertEqual(rules.choose_robust(scores, y), {"threshold": 3.8})
        self.assertIsNone(rules.choose_robust(scores[:, :4], y[:4]))
        # A nominal zero margin rounded down would admit a tied negative.
        self.assertIsNone(rules.choose_robust(np.tile(scores[0], (3, 1)), y))
        with self.assertRaises(ValueError):
            rules.choose_robust(scores[:1], y)

    def test_missing_cutoffs_count_all_misses(self):
        z = sample([1, -1], [2, 2], [3, 3])
        cuts = dict(primary=None, transfer_primary=0, transfer_strict=None, phase=None, transfer_high=None)
        settings = dict(base=cuts, detection=None, precision_family="ridge",
                        precision=None, timed_control=None, transfer_control=None)
        observed = rules.decide(z, settings)
        np.testing.assert_array_equal(observed["detection"], [True, False])
        self.assertFalse(observed["precision"].any())
        cuts["transfer_primary"] = None
        self.assertFalse(rules.decide(z, settings)["detection"].any())
        stats = selection.stats(observed["precision"], np.array([True, False]), np.arange(2),
                                np.zeros(2, dtype=bool))
        self.assertEqual(stats["fn"], 1)
        self.assertIsNone(stats["precision"])


class ScreenTests(unittest.TestCase):
    def test_avoid_cross_fold_ranking(self):
        # A pure cutoff sees no gain over itself even with a large fold offset.
        scores = np.array([[0.0, 1.0, 100.0, 101.0]])
        y = np.array([0, 1, 0, 1], bool)
        calls = y[None]
        folds = np.repeat([0, 1], 2)
        people = np.arange(len(y))
        det = selection.detection_checks(calls, calls, scores, y, people, folds=folds)
        self.assertEqual(det["matched_call_tp_gain"], [0])
        self.assertNotIn("eligible", det)
        prec = selection.precision_checks(calls, calls, scores, scores, y, people, folds=folds)
        self.assertEqual(prec["tp_over_transfer_ceiling"], [0])
        self.assertFalse(any(prec["differs_from_single_cutoff"].values()))
        self.assertNotIn("eligible", prec)

    def test_matched_call_ties_favor_the_reference(self):
        y = np.array([0, 1, 0, 1], bool)
        calls = np.array([[0, 1, 1, 0]], bool)
        d = selection.detection_checks(calls, calls, np.ones((1, 4)), y, np.arange(4))
        self.assertEqual(d["matched_call_tp_gain"], [-1])

    def test_repeated_assignments_do_not_shrink_uncertainty(self):
        y = np.array([1, 0, 1, 1, 0, 0], bool)
        p = np.repeat(np.arange(3), 2)
        a, b = np.array([1, 0, 0, 1, 1, 1], bool), np.array([0, 1, 1, 1, 0, 1], bool)
        records = [selection.paired_intervals([np.tile(a, (n, 1))], np.tile(b, (n, 1)), y, p,
                                              repeats=1000) for n in (1, 5)]
        self.assertEqual(*records)

    def test_precision_ranks_rates_before_coverage_and_disallows_runner_up(self):
        rows = {"ridge": dict(eligible=True, minimum_tp=20, minimum_patients=10),
                "robust": dict(eligible=True, minimum_tp=10, minimum_patients=5)}
        counts = {k: dict(ridge={"fp": 0, "tn": 99}, robust={"fp": 0, "tn": 99})
                  for k in ("combined", "degraded", "hf")}
        self.assertEqual(selection.pick_precision(rows, counts), "ridge")
        counts["hf"]["ridge"] = {"fp": 1, "tn": 9}
        counts["degraded"]["robust"] = {"fp": 2, "tn": 98}
        self.assertEqual(selection.pick_precision(rows, counts), "robust")
        for r in rows.values():
            r["eligible"] = False
        self.assertIsNone(selection.pick_precision(rows, counts))

    def test_worst_count_gain_beats_higher_mean(self):
        rows = {"crossdomain": dict(eligible=True, tp_gain=[2, 10], correct_gain=[3, 5],
                                    patient_recall_change=[0, 0]),
                "peers": dict(eligible=True, tp_gain=[30, 30], correct_gain=[1, 100],
                              patient_recall_change=[0.2, 0.2])}
        self.assertEqual(selection.pick_detection(rows), "crossdomain")
