"""The offline check must reject changes that would alter the scientific conclusion."""

from copy import deepcopy
import json
from pathlib import Path
import unittest

from examples import verify_replication as verify
from replication import record

REPORTS = Path(__file__).resolve().parents[1] / "reports"


class ReplicationChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = [record.read(REPORTS, name) for name in record.FILES]

    def setUp(self):
        self.training, self.receipt, self.predictions, self.result = deepcopy(self.records)
        self.combined = self.result["combined"]
        self.primary = self.combined["decisions"]["challenger"]["primary"]

    def reject(self, message):
        with self.assertRaisesRegex(ValueError, message):
            verify.check_evaluation(self.training, self.receipt, self.predictions, self.result)

    def test_saved_training_and_evaluation_reconcile(self):
        self.assertEqual(verify.verify_files(REPORTS, training_only=True), self.training)
        self.assertEqual(verify.verify_files(REPORTS), self.result)

    def test_earlier_reference_must_reproduce(self):
        self.training["reproduced_inter_sha256"] = "1" * 64
        with self.assertRaisesRegex(ValueError, "earlier model"):
            verify.check_training(self.training, REPORTS)

    def test_an_outer_group_cannot_contain_its_fitting_patients(self):
        self.training["validation"]["outer_folds"][0]["fit"]["children"] += 1
        with self.assertRaisesRegex(ValueError, "partition"):
            verify.check_training(self.training, REPORTS)

    def test_strict_cutoff_must_agree_with_the_frozen_margin(self):
        data = self.training["validation"]
        data["guard"]["margin"] = -1
        with self.assertRaisesRegex(ValueError, "calibration margin"):
            verify.check_training(self.training, REPORTS)

    def test_changed_input_bytes_break_the_chain(self):
        self.receipt["content_sha256"]["2024"] = "0" * 64
        self.reject("record chain")

    def test_altered_predictions_fail_even_if_the_result_was_relinked(self):
        self.predictions["years"]["2025"]["predictions_sha256"]["challenger"] = "0" * 64
        self.result["prediction_record_sha256"] = record.fingerprint(self.predictions)
        self.reject("predictions differ")

    def test_training_cutoffs_cannot_change_at_prediction(self):
        self.predictions["cutoffs"]["challenger"]["primary"] += 1
        self.result["prediction_record_sha256"] = record.fingerprint(self.predictions)
        self.reject("study lock")

    def test_all_eligible_recordings_count_including_those_without_events(self):
        self.predictions["years"]["2023"]["audit"]["recordings"] -= 1
        self.result["prediction_record_sha256"] = record.fingerprint(self.predictions)
        self.reject("Coverage")

    def test_a_single_annual_class_count_cannot_change(self):
        row = self.result["years"]["2023"]["decisions"]["reference"]["primary"]
        row["confusion"]["fn"] += 1
        self.reject("Class totals")

    def test_average_precision_must_allow_the_observed_calls(self):
        self.combined["ranking"]["challenger"]["average_precision"] = 0.01
        self.reject("Average precision is too low")

    def test_undefined_or_rounded_precision_cannot_replace_the_exact_value(self):
        self.primary["metrics"]["precision"] = None
        self.reject("precision disagrees")

    def test_numerical_goal_uses_the_same_rule_and_the_reference_primary(self):
        goal = self.combined["decisions"]["challenger"]["strict"]["goal_vs_reference_primary"]
        goal["all_three"] = not goal["all_three"]
        self.reject("joint target")

    def test_paired_verdict_requires_both_lower_endpoints(self):
        key = "both_lower_endpoints_positive"
        self.combined[key] = not self.combined[key]
        self.reject("comparison verdict")

    def test_paired_changes_must_be_possible(self):
        self.primary["changed_calls"]["new_detections"] += 1
        self.reject("switch counts")

    def test_children_with_any_false_call_have_their_own_denominator(self):
        self.primary["any_false_alarm_per_patient_upper_95"]["patients_with_calls"] = -1
        self.reject("child false alarm")

    def test_missing_a_child_counts_against_mean_recall(self):
        self.primary["patients_with_wheeze_missed_entirely"] += 1
        self.reject("children missed")

    def test_pooled_event_types_must_sum_across_years(self):
        self.primary["by_event_type"]["Wheeze"]["calls"] += 1
        with self.assertRaisesRegex(ValueError, "event types disagree"):
            verify._pool(self.result)

    def test_paired_draw_count_cannot_exceed_available_draws(self):
        self.primary["bootstrap"]["draws_with_both_precisions"] = 10001
        self.reject("paired draws")

    def test_audit_checks_both_coverage_and_record_link(self):
        audit = json.loads((REPORTS / "replication_audit.json").read_bytes())
        verify.check_audit(audit, self.result)
        for key, bad in [("inputs_sha256", "0" * 64), ("shared_between_groups", {}),
                         ("shared_between_children_within_release", {})]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "[Pp]atch"):
                verify.check_audit({**audit, key: bad}, self.result)
        audit["groups"]["2023"]["recordings"] -= 1
        with self.assertRaisesRegex(ValueError, "coverage"):
            verify.check_audit(audit, self.result)
