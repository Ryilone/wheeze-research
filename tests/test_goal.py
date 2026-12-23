import json
import unittest

import numpy as np

from wheeze.goal import check, ranking


def counts(tp, fp):
    return dict(tp=tp, fp=fp, tn=2267 - fp, fn=606 - tp)


class GoalTests(unittest.TestCase):
    def test_frozen_reference_and_strict_improvements(self):
        self.assertTrue(check(counts(374, 0))["all_three"])
        equal_recall = check(counts(373, 0))
        self.assertTrue(equal_recall["precision_100_percent"])
        self.assertTrue(equal_recall["higher_accuracy"])
        self.assertFalse(equal_recall["higher_recall"])
        self.assertFalse(equal_recall["all_three"])
        equal_correct = check(counts(374, 427))
        self.assertTrue(equal_correct["higher_recall"])
        self.assertFalse(equal_correct["higher_accuracy"])
        self.assertTrue(check(counts(374, 426))["higher_accuracy"])

    def test_exact_99_percent_is_secondary_and_requires_calls(self):
        result = check(counts(np.int64(396), 4))
        json.dumps(result, allow_nan=False)
        self.assertTrue(result["precision_at_least_99_percent"])
        self.assertTrue(result["all_three_at_99_percent"])
        self.assertFalse(result["precision_100_percent"])
        self.assertFalse(result["all_three"])
        self.assertFalse(check(counts(395, 4))["precision_at_least_99_percent"])
        no_calls = check(counts(0, 0))
        self.assertFalse(no_calls["precision_100_percent"])
        self.assertFalse(no_calls["precision_at_least_99_percent"])

    def test_tied_scores_do_not_combine_goals_from_different_points(self):
        ref = dict(tp=1, fp=1, tn=1, fn=1)
        result = ranking([1, 1, 0, 0], [3, 2, 2, 1], ref)
        self.assertEqual(result, {
            "most_true_positives_at_zero_fp": 1,
            "max_recall_at_zero_fp": 0.5,
            "most_true_positives_at_99_percent": 1,
            "max_recall_at_99_percent": 0.5,
            "highest_precision_with_both_improvements": 2 / 3,
            "counts_at_highest_precision": dict(tp=2, fp=1, tn=1, fn=0),
            "any_point_meets_all_three": False,
            "any_point_meets_all_three_at_99_percent": False,
        })
        json.dumps(result, allow_nan=False)

    def test_99_percent_can_be_reached_after_a_false_alarm(self):
        ref = dict(tp=98, fp=1, tn=0, fn=1)
        result = ranking([0] + [1] * 99, [2] + [1] * 99, ref)
        self.assertEqual(result["most_true_positives_at_zero_fp"], 0)
        self.assertEqual(result["max_recall_at_zero_fp"], 0)
        self.assertEqual(result["most_true_positives_at_99_percent"], 99)
        self.assertEqual(result["max_recall_at_99_percent"], 1)
        self.assertFalse(result["any_point_meets_all_three"])
        self.assertTrue(result["any_point_meets_all_three_at_99_percent"])

    def test_exact_99_percent_with_equal_accuracy_is_insufficient(self):
        ref = dict(tp=98, fp=0, tn=1, fn=1)
        calls = check(dict(tp=99, fp=1, tn=0, fn=0), ref)
        self.assertTrue(calls["precision_at_least_99_percent"])
        self.assertTrue(calls["higher_recall"])
        self.assertFalse(calls["all_three_at_99_percent"])
        result = ranking([1] * 99 + [0], [1] * 100, ref)
        self.assertEqual(result["max_recall_at_99_percent"], 1)
        self.assertFalse(result["any_point_meets_all_three_at_99_percent"])
        self.assertIsNone(result["counts_at_highest_precision"])

    def test_equal_precision_favors_more_detections(self):
        y = [1] * 606 + [0] * 2267
        result = ranking(y, np.arange(len(y))[::-1])
        self.assertTrue(result["any_point_meets_all_three"])
        self.assertEqual(result["counts_at_highest_precision"], counts(606, 0))
        self.assertEqual(result["highest_precision_with_both_improvements"], 1)

    def test_no_strict_accuracy_gain_or_qualifying_calls(self):
        ref = dict(tp=0, fp=0, tn=1, fn=1)
        result = ranking([1, 0], [2, 2], ref)
        self.assertIsNone(result["highest_precision_with_both_improvements"])
        self.assertIsNone(result["counts_at_highest_precision"])
        self.assertEqual(result["most_true_positives_at_99_percent"], 0)
        self.assertFalse(result["any_point_meets_all_three"])

    def test_invalid_counts_and_mismatched_totals(self):
        row = counts(374, 0)
        for invalid in (None, {}, {**row, "other": 0}, counts(607, 0), counts(1, -1),
                        counts(1.5, 0), counts(True, 0), {**row, "fp": np.nan},
                        {**row, "fn": 0, "tn": row["tn"] + row["fn"]}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                check(invalid)
            with self.subTest(reference=invalid), self.assertRaises(ValueError):
                check(row, invalid)
        with self.assertRaises(ValueError):
            check(counts(0, 0) | {"fn": 0}, counts(0, 0) | {"fn": 0})

    def test_invalid_ranking_inputs(self):
        ref = dict(tp=0, fp=0, tn=1, fn=1)
        for y, scores in (
            ([], []), ([1, 0], [1]), ([[1, 0]], [[1, 2]]), ([1, 0], [[1], [2]]),
            ([0, 0], [1, 2]), ([2, 0], [1, 2]), ([np.nan, 0], [1, 2]),
            ([1, 0], [1, np.inf]), ([1, 0], [np.nan, 0]), ([1, 0], ["1", "2"]),
            ([1, 0], [1j, 2]), ([0, 1, 0], [1, 2, 3]),
        ):
            with self.subTest(y=y, scores=scores), self.assertRaises(ValueError):
                ranking(y, scores, ref)
        with self.assertRaises(ValueError):
            ranking([1, 0], [1, 2], {**ref, "fn": 1.0})
