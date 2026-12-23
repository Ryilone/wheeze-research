import unittest

from wheeze.operating import choose_cutoffs, strict_across_splits


class OperatingTests(unittest.TestCase):
    def test_near_miss_does_not_round_up(self):
        # 98/99 rounds to 0.99, but the tied top scores cannot be split.
        result = choose_cutoffs(
            [1] * 98 + [0, 0], [0.8] * 99 + [0.1], [0, 1] * 50
        )
        self.assertIsNone(result["strict"])
        self.assertEqual(result["primary"]["precision"], 98 / 99)

    def test_exactly_99_percent_permits_higher_recall(self):
        # Lowering the cutoff adds one true and one false positive together.
        result = choose_cutoffs(
            [1] * 99 + [0, 0], [0.9] * 98 + [0.6, 0.6, 0.1], [0, 1] * 50 + [0]
        )
        self.assertEqual(result["strict"]["precision"], 0.99)
        self.assertEqual(result["strict"]["threshold"], 0.6)
        self.assertEqual(result["primary"], result["strict"])

    def test_predicting_nothing_cannot_pass(self):
        result = choose_cutoffs([0, 1, 0, 1], [0.9, 0.5] * 2, [0, 0, 1, 1])
        self.assertIsNone(result["strict"])
        self.assertEqual(result["rule"], "fallback_maximum_f1")

    def test_equal_recall_prefers_fewer_false_positives(self):
        result = choose_cutoffs(
            [1] * 99 + [0, 0], [0.9] * 99 + [0.6, 0.1], [0, 1] * 50 + [0]
        )
        self.assertEqual(result["strict"]["fp"], 0)
        self.assertEqual(result["primary"], result["strict"])

    def test_primary_requires_recall_in_every_fold(self):
        # At 0.9 fold zero has 75% accuracy but misses its only positive.
        result = choose_cutoffs(
            [1, 0, 0, 0, 1, 1, 0, 0],
            [0.6, 0.1, 0.1, 0.1, 0.9, 0.9, 0.6, 0.1],
            [0] * 4 + [1] * 4,
        )
        self.assertEqual(result["strict"]["threshold"], 0.9)
        self.assertEqual(result["primary"]["threshold"], 0.6)
        self.assertEqual(result["primary"]["minimum_fold_accuracy"], 0.75)
        self.assertEqual(result["rule"], "maximum_precision_with_floors")

    def test_primary_requires_accuracy_in_every_fold(self):
        # At 0.9 fold zero has 50% recall but only 2/3 accuracy.
        result = choose_cutoffs(
            [1, 1, 0, 1, 1, 0, 0],
            [0.9, 0.6, 0.1, 0.9, 0.9, 0.6, 0.1],
            [0] * 3 + [1] * 4,
        )
        self.assertEqual(result["strict"]["threshold"], 0.9)
        self.assertEqual(result["primary"]["threshold"], 0.6)

    def test_primary_accepts_both_floors_exactly(self):
        result = choose_cutoffs(
            [1, 1, 0, 0] * 2, [0.9, 0.1, 0.1, 0.1] * 2, [0] * 4 + [1] * 4
        )
        self.assertEqual(result["primary"]["minimum_fold_sensitivity"], 0.5)
        self.assertEqual(result["primary"]["minimum_fold_accuracy"], 0.75)
        self.assertEqual(result["rule"], "maximum_recall_at_99_percent_with_floors")

    def test_primary_prefers_precision_when_target_is_unreachable(self):
        # Both cutoffs meet the floors. At 0.6 recall doubles but precision drops.
        result = choose_cutoffs(
            [1, 1, 0, 0, 0, 0, 0, 0] * 2,
            [0.9, 0.6, 0.9, 0.6] + [0.1] * 4 + [0.9, 0.6, 0.6, 0.6] + [0.1] * 4,
            [0] * 8 + [1] * 8,
        )
        self.assertIsNone(result["strict"])
        self.assertEqual(result["primary"]["threshold"], 0.9)
        self.assertEqual(result["primary"]["precision"], 2 / 3)


class StrictAcrossSplitsTests(unittest.TestCase):
    def test_conservative_requires_one_hundred_calls_and_zero_false_alarms(self):
        y = [1] * 101 + [0]
        row = [0.95] * 100 + [0.55, 0.65]
        other = [0.85] * 100 + [0.5, 0.6]
        result = strict_across_splits(y, [row, other], conservative=True)
        self.assertEqual(result["threshold"], 0.85)
        self.assertEqual(result["minimum_sensitivity_across_splits"], 100 / 101)
        self.assertEqual(strict_across_splits(y, [row, other])["threshold"], 0.5)
        other[0] = 0.55
        self.assertIsNone(strict_across_splits(y, [row, other], conservative=True))

    def test_each_assignment_must_pass_the_count_check(self):
        y = [1] * 99 + [0]
        first = [0.9] * 50 + [0.4] * 49 + [0.6]
        second = [0.95] * 40 + [0.5] * 59 + [0.7]
        # At 0.4 both rows are exactly 99/100. At 0.5 row one misses
        # enough positives to fall below the target.
        result = strict_across_splits(y, [first, second])
        self.assertEqual(result["threshold"], 0.4)
        self.assertEqual(result["minimum_sensitivity_across_splits"], 1.0)

    def test_attainable_on_each_row_but_no_common_threshold(self):
        result = strict_across_splits([0, 1], [[0.1, 0.2], [0.8, 0.9]])
        self.assertIsNone(result)

    def test_maximizes_worst_recall_and_breaks_ties_upward(self):
        result = strict_across_splits(
            [1, 1, 1, 0], [[0.95, 0.91, 0.4, 0.8], [0.92, 0.85, 0.84, 0.3]]
        )
        self.assertEqual(result["threshold"], 0.85)
        self.assertEqual(result["minimum_sensitivity_across_splits"], 2 / 3)

    def test_bad_shapes_and_nonfinite_scores_fail(self):
        for rows in ([], [1, 0], [[0.2]], [[0.2, float("nan")]]):
            with self.subTest(scores=rows), self.assertRaises(ValueError):
                strict_across_splits([1, 0], rows)
