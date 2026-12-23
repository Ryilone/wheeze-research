"""Synthetic checks for the scoring module. No recording or annotation is read."""

import json
import sys
import unittest

import numpy as np

from smartped import analysis
from wheeze.metrics import decision_metrics


def example():
    """Six invented patients in two folds with hand-countable decisions."""
    y = np.array([1, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0])
    patient = np.array([901, 901, 901, 902, 903, 903, 904, 904, 905, 905, 905, 906])
    fold = np.array([71] * 6 + [72] * 6)
    ranks = np.array([.9, .4, .5, .1, .8, .2, .3, .6, .7, .9, .1, .2])
    scores = {"baseline": ranks, "primary": y + ranks / 10, "format": np.zeros(12)}
    calls = {
        "baseline": np.array([1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0], dtype=bool),
        "primary": np.array([1, 1, 0, 0, 1, 0, 0, 1, 1, 1, 0, 0], dtype=bool),
        "strict": np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=bool),
    }
    return [y, patient, fold, scores, calls]


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = analysis.evaluate(*example())

    def test_decisions_match_hand_counts(self):
        row = self.result["decisions"]["primary"]
        self.assertEqual(row["confusion"], {"tn": 5, "fp": 1, "fn": 1, "tp": 5})
        self.assertEqual(row["calls"], 6)
        self.assertEqual(row["patients_with_calls"], 4)
        self.assertEqual(row["patients_with_detections"], 3)
        self.assertEqual(row["patients_with_false_alarms"], 1)
        self.assertEqual(row["patients_with_wheeze_missed_entirely"], 1)
        self.assertEqual(row["mean_patient_recall"], 0.75)
        self.assertEqual(row["most_detections_on_one_patient"], 2)
        change = row["change_from_baseline"]
        self.assertEqual(
            [change[k] for k in ("new_detections", "lost_detections",
                                 "new_false_alarms", "removed_false_alarms")], [2, 0, 0, 1])
        self.assertAlmostEqual(change["metrics"]["precision"], 5 / 6 - 3 / 5)
        self.assertAlmostEqual(change["mean_patient_recall"], 0.25)
        self.assertNotIn("change_from_baseline", self.result["decisions"]["baseline"])
        self.assertNotIn("paired_change_95", self.result["decisions"]["baseline"]["bootstrap"])

    def test_ranks_stay_within_folds_and_use_the_stated_weights(self):
        y = np.array([1, 0, 0, 0, 1, 1, 0])
        fold = np.array([1, 1, 1, 1, 2, 2, 2])
        values = np.array([.9, .1, .2, .3, .1, .5, .3])
        row = analysis._ranking(y, fold, values)
        self.assertEqual([r["roc_auc"] for r in row["folds"]], [1, 0.5])
        self.assertAlmostEqual(row["pair_weighted_roc_auc"], (3 * 1 + 2 * 0.5) / 5)
        second = (1 + 2 / 3) / 2
        self.assertAlmostEqual(row["positive_weighted_average_precision"], (1 + 2 * second) / 3)
        self.assertEqual(row, analysis._ranking(y, fold, values + 100 * fold))

    def test_a_single_class_fold_has_no_rank_or_weight(self):
        y, fold = np.array([1, 0, 1, 1]), np.array([1, 1, 2, 2])
        row = analysis._ranking(y, fold, np.array([.1, .9, .5, .6]))
        self.assertEqual(row["folds"][1], {"average_precision": None, "roc_auc": None})
        self.assertEqual(row["positive_weighted_average_precision"], 0.5)
        self.assertEqual(row["pair_weighted_roc_auc"], 0)
        empty = analysis._ranking(y[2:], fold[2:], np.array([.5, .6]))
        self.assertIsNone(empty["pair_weighted_roc_auc"])

    def test_draws_keep_every_fold_at_its_patient_count(self):
        strata = np.array([4, 9, 4, 9, 9])
        draw = analysis._draws(strata)
        self.assertEqual(draw.shape, (2000, 5))
        self.assertTrue(np.all(np.sum(strata[draw] == 4, axis=1) == 2))
        self.assertTrue(np.array_equal(draw, analysis._draws(strata)))
        self.assertTrue(any(len(set(row)) < 5 for row in draw))

    def test_rates_agree_with_shared_metrics_and_count_repeated_patients(self):
        table = np.array([[1, 1, 1, 3], [2, 0, 1, 0], [4, 0, 0, 0]])
        rates = analysis._rates(table, np.array([[0, 0, 1], [2, 2, 2]]))
        shared = decision_metrics(dict(tn=4, fp=2, fn=3, tp=6))
        for name, key in (("precision", "precision"), ("recall", "sensitivity"),
                          ("accuracy", "accuracy"), ("f1", "f1")):
            self.assertAlmostEqual(rates[name][0], shared[key])
        self.assertAlmostEqual(rates["mean_patient_recall"][0], 0.5)
        self.assertEqual(rates["accuracy"][1], 1)
        for name in ("precision", "recall", "f1", "mean_patient_recall"):
            self.assertTrue(np.isnan(rates[name][1]))

    def test_invalid_draws_are_skipped_and_counted(self):
        values = np.array([np.nan, .5, .5, np.nan])
        row = analysis._intervals({"precision": values}, False)["precision"]
        self.assertEqual(row, {"interval_95": [.5, .5], "valid_draws": 2, "zero_width": True})
        row = analysis._intervals({"recall": values[:1]}, False)["recall"]
        self.assertEqual(row, {"interval_95": None, "valid_draws": 0, "zero_width": False})

    def test_boundary_precision_has_no_interval_or_paired_interval(self):
        strict = self.result["decisions"]["strict"]["bootstrap"]
        self.assertTrue(strict["precision_suppressed_at_boundary"])
        for part in ("percentile_95", "paired_change_95"):
            self.assertIsNone(strict[part]["precision"]["interval_95"])
            self.assertTrue(0 < strict[part]["precision"]["valid_draws"] < 2000)
            self.assertIsNotNone(strict[part]["recall"]["interval_95"])
        primary = self.result["decisions"]["primary"]["bootstrap"]
        self.assertFalse(primary["precision_suppressed_at_boundary"])
        self.assertIsNotNone(primary["paired_change_95"]["precision"]["interval_95"])
        data = example()
        data[4]["baseline"] = data[0] == 1
        pair = analysis.evaluate(*data)["decisions"]["primary"]["bootstrap"]
        self.assertIsNotNone(pair["percentile_95"]["precision"]["interval_95"])
        self.assertIsNone(pair["paired_change_95"]["precision"]["interval_95"])

    def test_identical_decisions_have_no_paired_change(self):
        data = example()
        data[4]["primary"] = data[4]["baseline"].copy()
        data[4]["strict"] &= data[4]["primary"]
        row = analysis.evaluate(*data)["decisions"]["primary"]
        for change in row["bootstrap"]["paired_change_95"].values():
            self.assertEqual(change["interval_95"], [0, 0])

    def test_patient_risk_bounds(self):
        strict = self.result["decisions"]["strict"]["any_false_alarm_patient_risk_upper_95"]
        self.assertAlmostEqual(strict["patients_with_calls"], 0.95)
        self.assertAlmostEqual(strict["all_patients"], 1 - 0.05 ** (1 / 6))
        self.assertIn("independent", strict["assumption"])
        self.assertEqual(analysis._upper(3, 3), 1)

    def test_empty_calls_have_undefined_precision(self):
        data = example()
        data[4]["strict"] = np.zeros(12, dtype=bool)
        row = analysis.evaluate(*data)["decisions"]["strict"]
        self.assertIsNone(row["metrics"]["precision"])
        self.assertIsNone(row["change_from_baseline"]["metrics"]["precision"])
        self.assertEqual(row["bootstrap"]["percentile_95"]["precision"],
                         {"interval_95": None, "valid_draws": 0, "zero_width": False})
        bounds = row["any_false_alarm_patient_risk_upper_95"]
        self.assertIsNone(bounds["patients_with_calls"])
        self.assertGreater(bounds["all_patients"], 0)

    def test_strict_is_a_primary_call_or_the_analysis_fails(self):
        data = example()
        data[4]["strict"][2] = True
        with self.assertRaisesRegex(ValueError, "primary"):
            analysis.evaluate(*data)

    def test_targets_cannot_mix_decisions(self):
        self.assertTrue(self.result["primary_gains_both"])
        self.assertTrue(self.result["strict_nonempty_zero_fp"])
        for name in ("primary", "strict"):
            row = self.result["decisions"][name]
            self.assertTrue(row["sparse"])
            self.assertFalse(row["goal"]["all_three"])
        data = example()
        data[4]["strict"][:] = False
        result = analysis.evaluate(*data)
        self.assertFalse(result["strict_nonempty_zero_fp"])
        self.assertTrue(result["decisions"]["strict"]["no_calls"])
        self.assertTrue(result["decisions"]["strict"]["bootstrap"]["percentile_95"]["recall"]["zero_width"])

    def test_exact_ninety_nine_ties_and_sparse_boundary(self):
        y = np.repeat([1, 0], 100)
        patient = np.arange(200)
        fold = patient % 5
        scores = {k: np.zeros(200) for k in analysis.SCORES}
        calls = {"baseline": patient < 98, "primary": (patient < 99) | (patient == 100),
                 "strict": patient < 9}
        result = analysis.evaluate(y, patient, fold, scores, calls)
        flags = result["decisions"]["primary"]["goal"]
        self.assertTrue(flags["precision_at_least_99_percent"])
        self.assertFalse(flags["precision_100_percent"])
        self.assertFalse(result["primary_gains_both"])  # Same accuracy.
        self.assertTrue(result["decisions"]["strict"]["sparse"])
        calls["baseline"] = patient < 97
        calls["strict"] = patient < 10
        result = analysis.evaluate(y, patient, fold, scores, calls)
        self.assertTrue(result["decisions"]["primary"]["goal"]["all_three_at_99_percent"])
        self.assertFalse(result["decisions"]["strict"]["sparse"])
        calls["baseline"] = (patient < 99) | (patient >= 190)
        result = analysis.evaluate(y, patient, fold, scores, calls)
        self.assertFalse(result["primary_gains_both"])  # Same recall.

    def test_output_is_plain_json_without_identifiers(self):
        def check(value):
            if type(value) is dict:
                self.assertTrue(all(type(key) is str for key in value))
                value = list(value.values())
            if type(value) is list:
                for item in value:
                    check(item)
            else:
                self.assertIn(type(value), (int, float, bool, str, type(None)))
        check(self.result)
        text = json.dumps(self.result, allow_nan=False)
        self.assertEqual(json.loads(text), self.result)
        data = example()
        order = np.random.default_rng(1).permutation(12)
        moved = [data[0][order], data[1][order] + 5000, data[2][order] - 300,
                 *({k: v[order] for k, v in group.items()} for group in data[3:])]
        self.assertEqual(analysis.evaluate(*moved), self.result)

    def test_wrong_types_and_values_are_rejected_without_quoting_them(self):
        y, patient, fold, scores, calls = example()
        bad = [
            (0, y.astype(bool)), (0, y.astype(float)), (0, y.tolist()), (0, y * 777),
            (0, np.ones(12, dtype=int)), (0, y[:, None]), (1, patient.astype(float)),
            (1, patient.astype(str)), (1, patient[:-1]), (2, fold.astype(object)),
            (2, np.where(np.arange(12) == 0, 777, fold)),
            (3, {**scores, "primary": y}), (3, {**scores, "primary": scores["primary"][:-1]}),
            (3, {**scores, "primary": np.where(y == 1, np.nan, 777.0)}),
            (3, {"baseline": scores["baseline"]}), (3, {**scores, "strict": scores["primary"]}),
            (4, {**calls, "strict": y}), (4, {**calls, "strict": calls["strict"].tolist()}),
            (4, {**calls, "strict": calls["strict"][:-1]}),
            (4, {**calls, "extra": calls["strict"]}),
        ]
        for number, (position, value) in enumerate(bad):
            data = [y, patient, fold, scores, calls]
            data[position] = value
            with self.subTest(case=number), self.assertRaises(ValueError) as caught:
                analysis.evaluate(*data)
            self.assertNotRegex(str(caught.exception), r"\d")

    def test_inputs_are_unchanged_and_no_gpu_library_is_loaded(self):
        data, copy = example(), example()
        loaded = "torch" in sys.modules
        analysis.evaluate(*data)
        for a, b in zip(data[:3], copy[:3]):
            self.assertTrue(np.array_equal(a, b))
        for a, b in zip(data[3:], copy[3:]):
            self.assertTrue(all(np.array_equal(a[k], b[k]) for k in a))
        self.assertEqual("torch" in sys.modules, loaded)


if __name__ == "__main__":
    unittest.main()
