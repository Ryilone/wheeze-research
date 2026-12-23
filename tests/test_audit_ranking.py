"""Limits for monotone score combinations, including ties and the 99% boundary."""

import unittest

import numpy as np

from examples.audit_ranking import best_improving_counts, bounds


class RankingAuditTests(unittest.TestCase):
    def test_best_improving_counts_respect_ties_and_strict_improvements(self):
        y = np.array([1, 1, 0, 1, 0, 0])
        z = np.array([3, 2, 2, 1, 1, 0])
        self.assertIsNone(best_improving_counts(y, z, dict(tp=1, tn=3)))
        best = best_improving_counts(y, z, dict(tp=1, tn=2))
        self.assertEqual(best, dict(tp=2, fp=1, tn=2, fn=1))

    def test_tied_negative_prevents_a_perfect_call(self):
        y = np.array([1, 1, 0])
        result = bounds(y, {"a": [4, 2, 4], "b": [1, 3, 1]})
        self.assertEqual(result["tp_upper_bound_at_zero_fp"], 1)
        self.assertEqual(result["tp_upper_bound_at_99_percent"], 1)

    def test_allowing_one_false_alarm_requires_at_least_99_true_calls(self):
        y = np.r_[np.ones(99), 0, 0]
        result = bounds(y, {"a": np.r_[np.ones(99), 2, 0]})
        self.assertEqual(result["tp_upper_bound_by_fp_budget_from_zero"], [0, 99])
        self.assertEqual(result["tp_upper_bound_at_99_percent"], 99)
        # One positive now ties the lower negative. Even taking the other 98
        # requires the higher negative, so there is no nonempty 99% prefix.
        result = bounds(y, {"a": np.r_[np.ones(98), 0, 2, 0]})
        self.assertEqual(result["tp_upper_bound_by_fp_budget_from_zero"], [0, 98])
        self.assertEqual(result["tp_upper_bound_at_99_percent"], 0)

    def test_one_score_matches_exhaustive_threshold_sweep(self):
        rng = np.random.default_rng(15)
        y = np.r_[np.ones(240), np.zeros(35)]
        for _ in range(20):
            z = rng.integers(0, 20, len(y)) + rng.integers(0, 18) * y
            result = bounds(y, {"single": z})
            pairs = [(int(y[z >= t].sum()), int((1 - y[z >= t]).sum())) for t in np.unique(z)]
            perfect = max((tp for tp, fp in pairs if fp == 0), default=0)
            high = max((tp for tp, fp in pairs if tp >= 99 * fp), default=0)
            self.assertEqual(result["tp_upper_bound_at_zero_fp"], perfect)
            self.assertEqual(result["tp_upper_bound_at_99_percent"], high)

    def test_multiple_views_are_only_an_upper_bound(self):
        # Each positive forces one of two different negative examples.
        # No rule can call all 100 positives with just one false alarm.
        y = np.r_[np.ones(100), 0, 0]
        a = np.r_[np.ones(50), np.zeros(50), 1, 0]
        result = bounds(y, {"a": a, "b": 1 - a})
        self.assertEqual(result["tp_upper_bound_at_99_percent"], 100)
        self.assertEqual(result["tp_upper_bound_at_zero_fp"], 0)

    def test_checks_alignment_and_both_classes(self):
        for y, views in [
            ([0, 1], {}), ([1, 1], {"a": [0, 1]}), ([0, 1], {"a": [1]}),
            ([0, 1], {"a": [2, np.inf]}), ([0, 1], {"a": [[1, 2]]}),
        ]:
            with self.assertRaises(ValueError):
                bounds(y, views)
