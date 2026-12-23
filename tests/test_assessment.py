"""Check patient-level uncertainty and the distinction between silence and precision."""

import json
import unittest
from types import SimpleNamespace

import numpy as np

from wheeze import assessment, metrics


class AssessmentTests(unittest.TestCase):
    def setUp(self):
        self.y = np.array([1, 1, 1, 0, 0, 1, 0, 0], dtype=np.int8)
        self.p = np.array([8, 8, 8, 8, 1, 2, 2, 4])
        self.examples = SimpleNamespace(y=self.y, patients=self.p)

    def test_perfect_observed_precision_can_miss_patients(self):
        calls = self.p == 8
        calls[3] = False
        row = assessment.assess(self.examples, calls, repeats=200)
        self.assertTrue(row["nonempty_zero_false_alarms"])
        self.assertEqual(row["confusion"], dict(tn=4, fp=0, fn=1, tp=3))
        self.assertEqual(row["mean_patient_recall"], 0.5)
        self.assertEqual(row["metrics"]["sensitivity"], 0.75)
        self.assertEqual(row["patients_with_wheeze_missed_entirely"], 1)
        self.assertEqual(row["most_detections_on_one_patient"], 3)
        bounds = row["any_false_alarm_per_patient_upper_95"]
        self.assertAlmostEqual(bounds["all_patients"], 1 - 0.05 ** 0.25)
        self.assertAlmostEqual(bounds["patients_with_calls"], 0.95)
        boot = row["bootstrap"]
        self.assertIsNone(boot["percentile_95"]["precision"])
        self.assertLess(boot["draws_with_precision"], boot["draws_with_both_classes"])
        json.dumps(row, allow_nan=False)

    def test_no_calls_has_undefined_precision_and_fails_the_goal(self):
        row = assessment.assess(self.examples, self.y == 2, repeats=100)
        self.assertFalse(row["nonempty_zero_false_alarms"])
        self.assertIsNone(row["metrics"]["precision"])
        self.assertIsNone(row["any_false_alarm_per_patient_upper_95"]["patients_with_calls"])
        self.assertEqual(row["bootstrap"]["draws_with_precision"], 0)
        self.assertEqual(row["confusion"]["fn"], 4)

    def test_reproduces_direct_resampling_and_paired_changes(self):
        calls = self.p == 8
        ref = self.p == 2
        new = assessment.bootstrap(self.y, calls, self.p, reference=ref, repeats=150)
        direct = metrics.bootstrap(self.y, calls.astype(float), self.p, 0.5,
                                   reference=(ref.astype(float), 0.5), repeats=150)
        for group in ("percentile_95", "paired_change_95"):
            for key, value in new[group].items():
                self.assertEqual(value, direct[group][key])
        self.assertEqual(new["draws_with_both_precisions"], direct["draws_with_both_precisions"])

    def test_all_patients_with_false_alarms(self):
        calls = self.y == 0
        row = assessment.assess(self.examples, calls, repeats=50)
        self.assertEqual(row["any_false_alarm_per_patient_upper_95"]["all_patients"], 1)
        self.assertEqual(row["metrics"]["precision"], 0)
        self.assertFalse(row["nonempty_zero_false_alarms"])

    def test_paired_call_counts_and_prediction_replay(self):
        a, b = self.p == 8, self.p == 2
        row = assessment.assess(self.examples, a, reference=b, repeats=150)
        self.assertEqual(row["changed_calls"], dict(new_detections=3, lost_detections=1,
                                                   new_false_alarms=1, removed_false_alarms=1))
        first = assessment.prediction_digest(self.p, dict(a=a, b=b))
        self.assertEqual(first, assessment.prediction_digest(self.p.astype(float), dict(b=b, a=a)))
        for mask in (b, None, np.zeros_like(a)):
            self.assertNotEqual(first, assessment.prediction_digest(self.p, dict(a=mask, b=b)))

    def test_incomplete_or_continuous_predictions_rejected(self):
        for calls in [self.p[:-1] == 1, self.p * 0.01, np.ones(7, dtype=bool)]:
            with self.assertRaises(ValueError):
                assessment.summarize(self.y, calls, self.p)
