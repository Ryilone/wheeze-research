import unittest
from types import SimpleNamespace

import numpy as np

from wheeze.metrics import (
    bootstrap, confusion, diagnostics, metrics, microphone_summary, precision_averages,
    ranking_limits, target_check,
)


class MetricsTests(unittest.TestCase):
    def test_microphone_audit_partitions_cycles_and_conserves_the_confusion_matrix(self):
        data = SimpleNamespace(
            y=np.array([0, 1, 1, 1, 0, 1]),
            patients=np.array([1, 1, 1, 1, 1, 2]),
            stems=np.array(["1_S_L_mc_A", "1_S_R_mc_A"] * 2 + ["1_S_L_sc_A", "2_S_L_mc_A"]),
            bounds=np.array([[0, 1], [0, 1], [1, 2], [1, 2], [0, 1], [0, 1]]),
        )
        z = np.array([1.0, -1.0, 0.0, 1.0, -1.0, -1.0])
        rows = microphone_summary(data, z, {"primary": {"threshold": 0}, "strict": None})
        self.assertEqual(rows["unpaired"]["groups"], 2)
        self.assertEqual(rows["aligned_mixed"]["groups"], 1)
        self.assertEqual(rows["aligned_mixed"]["confusion"]["primary"]["fp"], 1)
        self.assertEqual(rows["aligned_uniform"]["confusion"]["primary"]["tp"], 2)
        self.assertEqual(sum(row["cycles"] for row in rows.values()), len(z))
        self.assertTrue(all(row["confusion"]["strict"] is None for row in rows.values()))
        for key, count in confusion(data.y, z >= 0).items():
            self.assertEqual(sum(row["confusion"]["primary"][key] for row in rows.values()),
                             count)

    def test_precision_averages_use_true_support(self):
        averages = precision_averages(dict(tp=2, fp=2, fn=1, tn=5))
        self.assertEqual(averages["wheeze"], 0.5)
        self.assertEqual(averages["no_wheeze"], 5 / 6)
        self.assertEqual(averages["micro"], 0.7)
        self.assertAlmostEqual(averages["macro"], (0.5 + 5 / 6) / 2)
        self.assertAlmostEqual(averages["weighted_by_support"], 0.3 * 0.5 + 0.7 * 5 / 6)
        constant = precision_averages(dict(tp=0, fp=0, fn=3, tn=7))
        for key in ("wheeze", "macro", "weighted_by_support"):
            self.assertIsNone(constant[key])

    def test_confusion_and_ranking_with_tied_scores(self):
        y = np.array([1, 0, 1, 0, 0])
        scores = np.array([0.9, 0.6, 0.6, 0.3, 0.1])
        counts = confusion(y, scores >= 0.6)
        self.assertEqual(counts, {"tn": 2, "fp": 1, "fn": 0, "tp": 2})
        result = metrics(y, scores, 0.6)
        self.assertAlmostEqual(result["precision"], 2 / 3)
        self.assertAlmostEqual(result["sensitivity"], 1)
        self.assertAlmostEqual(result["specificity"], 2 / 3)
        self.assertAlmostEqual(result["f1"], 4 / 5)
        self.assertAlmostEqual(result["average_precision"], 1 / 2 + 1 / 3)
        self.assertAlmostEqual(result["roc_auc"], 5.5 / 6)

    def test_constant_reference_has_no_defined_precision(self):
        y = np.array([0, 0, 0, 1])
        result = metrics(y, np.full(4, 0.25), 0.5)
        self.assertIsNone(result["precision"])
        self.assertEqual(result["average_precision"], 0.25)
        self.assertEqual(result["balanced_accuracy"], 0.5)
        self.assertEqual(result["roc_auc"], 0.5)

    def test_bootstrap_keeps_whole_patients_together(self):
        # Patients have different cycle counts but identical prevalence. Every
        # whole-patient draw must retain exactly the same constant-score AP.
        patients = np.array([1, 1, 2, 2, 2, 2])
        y = np.array([0, 1, 0, 0, 1, 1])
        result = bootstrap(y, np.ones(6), patients, 0.5, repeats=20)
        self.assertEqual(result["percentile_95"]["average_precision"], [0.5, 0.5])
        self.assertEqual(result["draws_with_both_classes"], 20)

    def test_paired_bootstrap_uses_the_same_patients_for_both_models(self):
        patients = np.array([1, 1, 2, 2, 2, 2])
        y = np.array([0, 1, 0, 0, 1, 1])
        scores = np.array([0.2, 0.8, 0.7, 0.6, 0.4, 0.3])
        result = bootstrap(y, scores, patients, 0.5, repeats=40, reference=(scores, 0.5))
        self.assertEqual(result["draws_with_both_precisions"], 40)
        for interval in result["paired_change_95"].values():
            self.assertEqual(interval, [0.0, 0.0])

    def test_no_positive_predictions_cannot_show_precision_improvement(self):
        y = np.array([0, 1, 0, 1])
        scores = np.zeros(len(y))
        result = bootstrap(y, scores, np.array([1, 1, 2, 2]), 0.5, repeats=5,
                           reference=(np.ones(len(y)), 0.5))
        self.assertIsNone(result["paired_change_95"]["precision"])
        self.assertEqual(result["draws_with_both_precisions"], 0)
        self.assertIsNone(result["percentile_95"]["precision"])

    def test_target_requires_all_goals_at_the_same_cutoff(self):
        def counts(tp, fp):
            return dict(tp=tp, fp=fp, tn=2267 - fp, fn=606 - tp)

        baseline = counts(276, 451)
        self.assertTrue(target_check(counts(277, 2), baseline)["all_three"])
        self.assertFalse(target_check(counts(277, 3), baseline)["all_three"])
        self.assertFalse(target_check(counts(276, 0), baseline)["all_three"])
        self.assertFalse(target_check(counts(0, 0), baseline)["precision_at_least_99_percent"])
        self.assertFalse(target_check(counts(297, 3), counts(296, 0))["higher_accuracy"])
        with self.assertRaises(ValueError):
            target_check({**counts(277, 2), "fn": 0}, baseline)

    def test_descriptive_curve_never_splits_tied_scores(self):
        y = np.array([1, 1, 0, 0, 0, 0])
        scores = np.array([0.9, 0.7, 0.7, 0.3, 0.1, 0.0])
        old = dict(tp=1, fn=1, fp=3, tn=1)
        limits = ranking_limits(y, scores, old)
        self.assertEqual(limits["most_true_positives_at_99_percent"], 1)
        self.assertFalse(limits["any_point_meets_all_three"])
        self.assertEqual(limits["highest_precision_with_both_improvements"], 2 / 3)
        self.assertTrue(ranking_limits(y, y, old)["any_point_meets_all_three"])
        perfect = dict(tp=2, fn=0, fp=0, tn=4)
        self.assertIsNone(ranking_limits(y, y, perfect)["highest_precision_with_both_improvements"])

    def test_within_patient_auc_excludes_single_class_patients(self):
        result = diagnostics(
            np.array([0, 1, 1]), np.array([0.1, 0.8, 0.4]), np.array([1, 1, 2]),
            np.array(["A", "B", "B"]), np.array([1, 0, 1]), 0.5,
        )
        self.assertEqual(result["patients_with_both_classes"], 1)
        self.assertEqual(result["mean_within_patient_roc_auc"], 1)
        self.assertEqual(result["by_annotation"]["both"]["predicted_positive"], 0)
        self.assertEqual(result["by_device"]["B"]["confusion"]["fn"], 1)
        self.assertEqual(result["patients_with_wheeze_missed_entirely"], 1)
        self.assertEqual(result["mean_patient_sensitivity"], 0.5)

    def test_macro_recall_excludes_people_without_positive_cycles(self):
        y = np.array([1, 1, 1, 1, 0, 0, 0])
        result = diagnostics(y, np.array([0.8, 0.9, 0.7, 0.1, 0.6, 0.7, 0.1]),
                             np.array([1, 1, 1, 2, 3, 3, 3]), np.full(7, "A"),
                             np.zeros(7), 0.5)
        self.assertEqual(result["mean_patient_sensitivity"], 0.5)
        self.assertEqual(result["patients_with_true_positives"], 1)
        self.assertEqual(result["true_positives_from_five_largest_contributors"], 3)
        self.assertEqual(result["patients_with_false_positives"], 1)
        self.assertEqual(result["most_false_positives_in_one_patient"], 2)

    def test_concentration_counts_patients_by_correct_detections(self):
        patients = np.repeat(np.arange(7), np.arange(1, 8))
        y = (patients > 0).astype(int)
        result = diagnostics(y, y.astype(float), patients, np.full(len(y), "A"),
                             np.zeros_like(y), 0.5)
        self.assertEqual(result["patients_with_true_positives"], 6)
        self.assertEqual(result["true_positives_from_five_largest_contributors"], 3+4+5+6+7)
