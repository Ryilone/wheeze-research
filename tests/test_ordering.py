"""Exhaustively compare the limits to monotone rules on small artificial scores."""

import unittest
from itertools import product

import numpy as np

from wheeze import ordering


class EvidenceLimitsTests(unittest.TestCase):
    def test_every_positive_subset_and_its_forced_calls_respect_bounds(self):
        rng = np.random.default_rng(416)
        labels = np.r_[np.ones(5), np.zeros(7)]
        ref = dict(tp=2, fp=3, fn=3, tn=4)
        for _ in range(60):
            points = rng.integers(0, 5, (12, 3))
            views = dict(zip("abc", points.T))
            limits = ordering.evidence_limits(labels, views, ref)
            capacity = ordering._capacity(ordering._forced_calls(labels, views))
            best = np.zeros(8, int)
            for mask in product([False, True], repeat=5):
                # Every monotone classifier that selects these positives
                # also selects all points above them, including ties.
                selected = points[:5][np.array(mask)]
                predicted = (points[:, None] >= selected).all(axis=2).any(axis=1)
                tp, fp = int(predicted[:5].sum()), int(predicted[5:].sum())
                best[fp:] = np.maximum(best[fp:], tp)
                if tp > ref["tp"] and tp + 7 - fp > ref["tp"] + ref["tn"]:
                    self.assertLessEqual(tp / (tp + fp), limits["precision_upper_bound_with_both_improvements"])
            self.assertTrue(np.all(best <= capacity))
            self.assertEqual(limits["tp_upper_bound_at_zero_fp"], best[0])
            self.assertEqual(limits["minimum_total_errors_lower_bound"],
                             np.min(5 - best + np.arange(8)))
            self.assertLessEqual(limits["minimum_fp_for_higher_recall_lower_bound"],
                                 np.flatnonzero(best > ref["tp"])[0])

    def test_all_three_by_three_relations_and_weighted_error_costs(self):
        # Enumerate every relation, including ties, disconnected components,
        # shared negatives and inputs with no forced calls. Compare all subsets
        # directly, without using any graph algorithm for the reference.
        budgets = np.arange(4)
        groups = np.asarray(list(product([False, True], repeat=3)))
        tp = groups.sum(axis=1)
        for entries in product([False, True], repeat=9):
            forced = np.array(entries).reshape(3, 3)
            fp = (groups[:, :, None] & forced).any(axis=1).sum(axis=1)
            upper = ordering._capacity(forced)
            self.assertTrue(np.all(upper[fp] >= tp))
            self.assertTrue(np.all(np.diff(upper) >= 0))
            self.assertEqual(upper[0], tp[fp == 0].max())
            for misses, alarms in [(1, 99), (1, 1), (1, 2), (3, 2), (10, 1)]:
                self.assertEqual((misses * (3 - upper) + alarms * budgets).min(),
                                 (misses * (3 - tp) + alarms * fp).min())

    def test_concave_bound_can_be_loose_between_attainable_points(self):
        # Three positives each require both negatives. With one false call
        # none can be found, even though interpolating endpoints would allow one.
        np.testing.assert_array_equal(ordering._capacity(np.ones((3, 2), bool)), [0, 0, 3])
        forced = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]], bool)
        # At two false calls the upper bound is two. Only one hit is attainable.
        np.testing.assert_array_equal(ordering._capacity(forced), [0, 0, 2, 4])

    def test_exact_integer_comparison_and_narrow_count_dtypes(self):
        labels = np.repeat([1, 0], [100, 100])
        ref = {k: np.int8(n) for k, n in dict(tp=75, fp=0, fn=25, tn=100).items()}
        values = np.array(2**53 + labels, dtype=np.int64)
        views = {"integer": values, "float": np.zeros(len(values))}
        row = ordering.evidence_limits(labels, views, ref)
        self.assertEqual(row["tp_upper_bound_at_zero_fp"], 100)
        self.assertEqual(row["precision_upper_bound_with_both_improvements"], 1)
        views["integer"] = -values
        self.assertIsNone(ordering.evidence_limits(
            labels, views, ref)["precision_upper_bound_with_both_improvements"])

    def test_incompatible_false_alarms_tighten_the_99_percent_limit(self):
        # Each pair has identical scores. Every positive forces a different
        # negative. A one-error budget cannot buy 99 or more true detections.
        x = np.arange(100)
        views = dict(rising=np.tile(x, 2), falling=np.tile(-x, 2))
        labels = np.repeat([0, 1], 100)
        ref = dict(tp=40, fp=40, fn=60, tn=60)
        row = ordering.evidence_limits(labels, views, ref)
        self.assertEqual(row["tp_upper_bound_by_fp_budget_from_zero"], [0, 1])
        self.assertEqual(row["tp_upper_bound_at_99_percent"], 0)
        self.assertIsNone(row["precision_upper_bound_with_both_improvements"])
        self.assertEqual(row["minimum_fp_for_higher_recall_lower_bound"], 41)

    def test_shared_negative_can_unlock_many_positives(self):
        y = np.repeat([0, 1], [3, 100])
        ref = dict(tp=20, fp=1, fn=80, tn=2)
        row = ordering.evidence_limits(y, {"a": np.r_[1, 0, 0, np.ones(100)]}, ref)
        self.assertEqual(row["tp_upper_bound_at_99_percent"], 100)
        self.assertEqual(row["tp_upper_bound_at_zero_fp"], 0)
        self.assertEqual(row["precision_upper_bound_with_both_improvements"], 100 / 101)
        with self.assertRaisesRegex(ValueError, "class totals"):
            ordering.evidence_limits(y, {"a": y}, {**ref, "fn": 79})
