import json
import unittest

import numpy as np

from wheeze.calibration import _patient_recall, choose, tone_folds


class ToneFoldTests(unittest.TestCase):
    def test_medians_keep_whole_patients_despite_outliers(self):
        periodic = np.zeros((6, 54))
        periodic[:, 13] = [0, 0, 100, 1, 0, 0]
        periodic[4, 31] = 2
        periodic[5, 49] = 3
        actual = tone_folds([4, 4, 4, 3, 2, 1], periodic, n_folds=3)
        np.testing.assert_array_equal(actual, [0, 0, 0, 1, 2, 2])

    def test_equal_medians_stay_together_and_closest_cut_ties_go_lower(self):
        # Ranks have two cycles each. Cuts after two and four cycles tie.
        patients = np.array(["b", "a", "d", "c", "a", "d"], dtype=object)
        periodic = np.zeros((6, 54))
        periodic[:, 13] = [1, -1, 2, 1, 1, 4]
        expected = np.array([1, 0, 1, 1, 0, 1])
        for order in (np.arange(6), np.array([4, 2, 1, 5, 3, 0])):
            np.testing.assert_array_equal(
                tone_folds(patients[order], periodic[order], 2), expected[order]
            )

    def test_invalid_or_insufficient_tone_data(self):
        x = np.zeros((3, 54))
        x[:, 13] = [1, 2, 3]
        invalid = x.copy()
        invalid[0, 0] = np.nan
        for patients, features, n in (
            ([], x[:0], 2), ([1, 2], x, 2), ([[1], [2], [3]], x, 2),
            ([1, 2, 3], x[:, :-1], 2), ([1, 2, 3], invalid, 2),
            ([1, 2, 3], x, 1), ([1, 2, 3], x, 2.5), ([1, 2, 3], x, 4),
            ([1, 2, 3], x * 0, 2), ([1, 1, 1], x, 2),
        ):
            with self.subTest(patients=patients, n=n), self.assertRaises(ValueError):
                tone_folds(patients, features, n)


def _brute_force(y, rows, folds):
    """Evaluate inclusive predictions directly at every distinct score."""
    best = {"primary": None, "strict": None, "high_precision": None}
    ranks = {}
    for threshold in sorted(set(np.concatenate(list(rows.values())))):
        predictions = {key: scores >= threshold for key, scores in rows.items()}
        tp = [int(np.sum(pred & (y == 1))) for pred in predictions.values()]
        fp = [int(np.sum(pred & (y == 0))) for pred in predictions.values()]
        if min(tp) == 0:
            continue
        recall = min(tp) / int(y.sum())
        precision = min(t / (t + f) for t, f in zip(tp, fp))
        accuracy = min(np.mean(pred == y) for pred in predictions.values())
        grouped = predictions["grouped"]
        good_folds = all(
            grouped[(folds == k) & (y == 1)].mean() >= 0.60
            and (grouped[folds == k] == y[folds == k]).mean() >= 0.75
            for k in np.unique(folds)
        )
        allowed = {
            "primary": good_folds and recall >= 0.80 and accuracy >= 0.78,
            "strict": max(fp) == 0 and min(tp) >= 100,
            "high_precision": all(t >= 99 * f for t, f in zip(tp, fp)),
        }
        for name, eligible in allowed.items():
            rank = (precision if name == "primary" else 0, recall, threshold)
            if eligible and (name not in ranks or rank > ranks[name]):
                ranks[name] = rank
                best[name] = {
                    "threshold": float(threshold),
                    "minimum_sensitivity_across_splits": recall,
                    "minimum_precision_across_splits": precision,
                    "minimum_accuracy_across_splits": float(accuracy),
                }
    return best


class CalibrationTests(unittest.TestCase):
    def test_paired_rule_matches_exhaustive_common_cutoff_search(self):
        rng = np.random.default_rng(82)
        y = np.tile([1] * 8 + [0] * 15, 3)
        folds = np.arange(len(y)) // 23
        for _ in range(20):
            rows = {k: y * 6 + rng.integers(0, 9, size=len(y)) for k in ("grouped", "tone")}
            ref = {k: rows[k] >= rng.integers(6, 11) for k in reversed(rows)}
            choices = []
            for t in np.unique(list(rows.values())):
                pred = np.array([v >= t for v in rows.values()])
                calls = np.array([ref[k] for k in rows])
                if any(pred[0, (folds == f) & (y == 1)].mean() < 0.6
                       or (pred[0, folds == f] == y[folds == f]).mean() < 0.75 for f in range(3)):
                    continue
                tp = pred[:, y == 1].sum(1)
                correct = (pred == y).sum(1)
                if tp.min() < 0.8 * y.sum() or correct.min() < 0.78 * len(y):
                    continue
                dt = (tp - calls[:, y == 1].sum(1)).min()
                dc = (correct - (calls == y).sum(1)).min()
                choices.append((min(dt, dc), (tp / pred.sum(1)).min(), tp.min(), t, dt, dc))
            actual = choose(y, rows, folds, reference_calls=ref)["primary"]
            if choices:
                _, _, _, t, dt, dc = max(choices)
                self.assertEqual(actual["threshold"], t)
                self.assertEqual(actual["minimum_extra_detections"], dt)
                self.assertEqual(actual["minimum_extra_correct"], dc)
            else:
                self.assertIsNone(actual)

    def test_comparator_requires_aligned_decisions_for_every_assignment(self):
        y = np.tile([0, 1], 4)
        rows = {"grouped": y}
        for reference in ({}, {"grouped": y}, {"grouped": y[:-1] == 1}):
            with self.assertRaisesRegex(ValueError, "reference"):
                choose(y, rows, np.arange(len(y)) // 2, reference_calls=reference)

    def test_missing_peer_can_only_constrain_the_strict_rule(self):
        y = [1] * 101 + [0] * 11
        rows = {"grouped": [9] * 100 + [8] + [1] * 11}
        upper = {"grouped": [10] * 101 + [8] + [1] * 10}
        folds = np.arange(len(y)) % 2
        normal = choose(y, rows, folds)
        robust = choose(y, rows, folds, strict_upper=upper)
        self.assertEqual(normal["strict"]["threshold"], 8)
        self.assertEqual(robust["strict"]["threshold"], 9)
        self.assertEqual(robust["strict"]["minimum_sensitivity_across_splits"], 100 / 101)
        for point in ("primary", "high_precision"):
            self.assertEqual(normal[point], robust[point])
        upper["grouped"][101] = 9
        self.assertIsNone(choose(y, rows, folds, strict_upper=upper)["strict"])
        for invalid in ({}, {"grouped": [0] * len(y)}, {"grouped": [1]}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                choose(y, rows, folds, strict_upper=invalid)

    def test_patient_recall_matches_direct_mean_including_ties(self):
        y = np.array([0, 1, 1, 1, 1, 0, 1, 0])
        patients = np.array([1, 1, 1, 1, 2, 2, 3, 4])
        scores = np.array([3, 2, 3, 3, 1, 0, 3, 5], dtype=float)
        thresholds = np.array([4, 3, 2, 1, 0], dtype=float)
        expected = [np.mean([
            (scores[(patients == p) & (y == 1)] >= t).mean() for p in (1, 2, 3)
        ]) for t in thresholds]
        np.testing.assert_allclose(_patient_recall(y, scores, patients, thresholds), expected)

    def test_primary_protects_small_contributors_across_assignments(self):
        y = np.array(([1] * 5 + [0] * 10) * 2)
        folds = np.repeat([0, 1], 15)
        patients = np.array([1] * 4 + [2] + [3] * 10 + [4] * 4 + [5] + [6] * 10)
        # Eight detections cover just two of four patients with wheezes.
        rows = {"grouped": y * 9, "tone": ([9] * 4 + [8, 8] + [0] * 9) * 2}
        pooled = choose(y, rows, folds)
        protected = choose(y, rows, folds, patients=patients)
        self.assertEqual(pooled["primary"]["threshold"], 9)
        self.assertEqual(protected["primary"]["threshold"], 8)
        self.assertEqual(protected["primary"]["minimum_mean_patient_sensitivity"], 1.0)
        self.assertEqual(protected["high_precision"]["threshold"], 9)
        self.assertEqual(protected["high_precision"]["minimum_mean_patient_sensitivity"], 0.5)
        with self.assertRaisesRegex(ValueError, "one patient"):
            choose(y, rows, folds, patients=patients[:-1])

    def test_worst_precision_can_improve_while_combined_precision_falls(self):
        y = ([1] * 5 + [0] * 10) * 2
        grouped = ([9] * 5 + [8] + [1] * 9) * 2
        tone = ([9] * 4 + [8, 9] + [1] * 9) * 2
        # At 9 the two assignments have precision 10/10 and 8/10.
        # At 8 both reach 10/12, which beats the previous minimum.
        result = choose(y, {"grouped": grouped, "tone": tone}, np.repeat([0, 1], 15))
        self.assertEqual(result["primary"]["threshold"], 8.0)
        self.assertEqual(result["primary"]["minimum_precision_across_splits"], 10 / 12)

    def test_union_of_scores_and_grouped_floors_only_on_grouped_row(self):
        y = ([1] * 5 + [0] * 5) * 3
        folds = np.repeat(np.arange(3), 10)
        grouped = ([9] * 5 + [1] * 5) * 3
        # The other row misses three positives in fold zero, but its pooled
        # recall reaches 80%. Lowering to 6 admits a tied false alarm.
        other = [8, 8, 6, 6, 6, 6] + [1] * 4 + ([8] * 5 + [1] * 5) * 2
        result = choose(y, {"tone": other, "grouped": grouped}, folds)
        self.assertEqual(result["primary"], {
            "threshold": 8.0,
            "minimum_sensitivity_across_splits": 0.8,
            "minimum_precision_across_splits": 1.0,
            "minimum_accuracy_across_splits": 0.9,
        })
        self.assertEqual(result["high_precision"], result["primary"])
        self.assertIsNone(result["strict"])
        swapped = choose(y, {"tone": grouped, "grouped": other}, folds)
        self.assertEqual(swapped["primary"]["threshold"], 6.0)

    def test_primary_breaks_precision_ties_by_worst_recall_then_threshold(self):
        y = ([1] * 5 + [0] * 5) * 2
        grouped = [9] * 4 + [8] + [1] * 5 + [9] * 4 + [7] + [1] * 5
        tone = [9] * 4 + [8] + [1] * 5 + [9] * 4 + [6, 6] + [1] * 4
        result = choose(y, {"grouped": grouped, "tone": tone}, np.repeat([0, 1], 10))
        self.assertEqual(result["primary"]["threshold"], 8.0)
        self.assertEqual(result["primary"]["minimum_sensitivity_across_splits"], 0.9)

    def test_exact_fold_and_pooled_floors_are_inclusive(self):
        y = ([1] * 5 + [0] * 3) * 2
        grouped = [2] * 3 + [1] * 5 + [2] * 5 + [1] * 3
        result = choose(y, {"grouped": grouped}, np.repeat([0, 1], 8))
        self.assertEqual(result["primary"]["threshold"], 2.0)

        y = np.array([1] * 10 + [0] * 40)
        for tp, fp, feasible in ((8, 9, True), (8, 10, False), (7, 0, False)):
            other = [1] * tp + [0] * (10 - tp) + [1] * fp + [0] * (40 - fp)
            result = choose(y, {"grouped": y, "tone": other}, np.arange(50) % 2)
            with self.subTest(tp=tp, fp=fp):
                self.assertEqual(result["primary"] is not None, feasible)
                if feasible:
                    self.assertEqual(result["primary"]["minimum_accuracy_across_splits"], 0.78)

    def test_no_fallback_if_one_grouped_fold_fails_either_floor(self):
        y = np.array([1] * 5 + [0] * 15 + [1] * 10 + [0] * 10)
        for errors in (slice(0, 3), slice(5, 11)):
            grouped = y.copy()
            grouped[errors] = 1 - grouped[errors]
            result = choose(y, {"grouped": grouped}, np.repeat([0, 1], 20))
            self.assertIsNone(result["primary"])

    def test_strict_requires_100_true_positives_in_every_row(self):
        y = [1] * 102 + [0, 0]
        rows = {
            "grouped": [9] * 100 + [4, 4, 6, 1],
            "tone": [8] * 100 + [5, 5, 6, 1],
        }
        folds = np.arange(len(y)) % 2
        result = choose(y, rows, folds)
        self.assertEqual(result["strict"], {
            "threshold": 8.0,
            "minimum_sensitivity_across_splits": 100 / 102,
            "minimum_precision_across_splits": 1.0,
            "minimum_accuracy_across_splits": 102 / 104,
        })
        self.assertEqual(result["high_precision"]["threshold"], 4.0)
        self.assertEqual(result["high_precision"]["minimum_precision_across_splits"], 102 / 103)
        rows["tone"][0] = 5
        self.assertIsNone(choose(y, rows, folds)["strict"])

    def test_high_precision_rejects_rounding_and_empty_calls(self):
        for n in (98, 99):
            y = [1] * n + [0, 0]
            rows = {"grouped": [9] * n + [1, 1], "tone": [8] * (n + 1) + [1]}
            result = choose(y, rows, np.arange(len(y)) % 2)
            self.assertIsNone(result["strict"])
            if n == 98:
                self.assertIsNone(result["high_precision"])
            else:
                self.assertEqual(result["high_precision"]["minimum_precision_across_splits"], 0.99)

    def test_matches_brute_force_on_tied_scores(self):
        rng = np.random.default_rng(617)
        for positives in (5, 36):
            y = np.tile([1] * positives + [0] * 12, 3)
            folds = np.repeat(np.arange(3), positives + 12)
            for separation in range(10):
                rows = {name: rng.integers(0, 7, len(y)) + separation * y
                        for name in ("tone", "grouped", "device")}
                actual = choose(y, rows, folds)
                self.assertEqual(actual, _brute_force(y, rows, folds))
                json.dumps(actual, allow_nan=False)

    def test_rejects_invalid_inputs(self):
        y = [0, 1, 0, 1]
        masked = np.ma.array(y, mask=[False, True, False, False])
        rows = {"grouped": y}
        folds = [0, 0, 1, 1]
        for labels, scores, groups in (
            ([], {}, []), ([y], rows, folds), ([1] * 4, rows, folds),
            (masked, rows, folds), (y, {"grouped": masked}, folds),
            ([0, 2, 0, 1], rows, folds), ([0, 1, np.nan, 0], rows, folds),
            (y, {}, folds), (y, [y], folds), (y, {"tone": y}, folds),
            (y, {"grouped": [y]}, folds), (y, {**rows, "tone": y[:-1]}, folds),
            (y, {**rows, "tone": [0, 1, 0, np.inf]}, folds),
            (y, {"grouped": [0, 1, 0, np.nan]}, folds), (y, {"grouped": ["0"] * 4}, folds),
            (y, rows, [folds]), (y, rows, folds[:-1]), (y, rows, [0] * 4),
            (y, rows, [0, 0, np.nan, 1]), (y, rows, y),
        ):
            with self.subTest(labels=labels, scores=scores, groups=groups):
                with self.assertRaises(ValueError):
                    choose(labels, scores, groups)
