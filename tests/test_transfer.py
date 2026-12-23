"""Patient isolation, training locks and fair comparison using only synthetic data."""

import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np

from examples import audit_ranking, nested_patients
from examples.verify_reports import verify
from tests.test_data import archive
from tests.test_validation import examples
from wheeze import detector, transfer, transfer_validation, validation
from wheeze.data import ROOT
from wheeze.experiment import _score_summary
from wheeze.figure import figure


def scores(rows):
    # Positive and negative classes alternate in examples(), and occur in pairs
    # in the synthetic ZIP. Only the indexing scheme is used by the spy.
    return {key: rows.copy() for key in ["periodicity", "contrast", "compressed", "joint"]}


class TransferFoldTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        _, self.cycles = examples()
        n = len(self.cycles.y)
        self.quiet = np.zeros(n)
        self.inputs = detector.Inputs(np.tile(np.arange(n)[:, None], (1, 54)), {})
        self.extra = object()
        self.visits = []

        def fit(inputs, y, supplement, device):
            ids = inputs.periodic[:, 0]
            self.assertIs(supplement, self.extra)
            np.testing.assert_array_equal(y, self.cycles.y[ids])
            people = set(self.cycles.patients[ids])

            def predict(held):
                idx = held.periodic[:, 0]
                other = set(self.cycles.patients[idx])
                self.assertTrue(people.isdisjoint(other))
                self.visits.append((people, other, idx))
                return scores(np.where(idx % 2 == 1, 6.0, -6.0))

            return SimpleNamespace(components=predict)

        self.enterContext(patch("wheeze.joint.fit", side_effect=fit))

    def test_all_training_assignments_and_nested_isolation(self):
        args = (self.inputs, self.cycles, self.quiet, self.extra, "cpu")
        result, folds, oof = transfer_validation.validate(*args)
        self.assertEqual(set(result["calibration"]),
                         {"grouped", "shuffled_42", "shuffled_617", "tone", "device"})
        self.assertEqual(len(self.visits), 22)
        self.assertCountEqual(np.concatenate([rows for _, _, rows in self.visits]),
                              np.tile(np.arange(len(folds)), 5))
        self.assertEqual(len(result["selection_sha256"]), 64)
        self.assertIsNone(result["cutoffs"]["strict"])  # Fewer than 100 positive examples.
        self.assertIsNone(result["missing_recording_check"]["with_constraint"])
        self.assertIn("without_corroboration", result["controls_on_complete_recordings"])
        self.assertIn("upper_scores", result["calibration"]["grouped"])
        self.assertIsNotNone(result["cutoffs"]["primary"])
        self.visits.clear()
        nested = transfer_validation.stress_test(*args, folds, oof, result["cutoffs"])
        self.assertEqual(nested["folds_without_cutoff"]["strict"], list(range(5)))
        self.assertIsNone(nested["pooled_metrics"]["strict"]["precision"])
        self.assertEqual(nested["pooled_confusion"]["strict"]["fn"], int(self.cycles.y.sum()))
        self.assertEqual(len(self.visits), 5 * 22)
        for k in range(5):
            outer = set(self.cycles.patients[folds == k])
            for fit, held, _ in self.visits[22 * k:22 * (k + 1)]:
                self.assertTrue(outer.isdisjoint(fit | held))
        json.dumps(nested, allow_nan=False)

    def test_equal_patient_recall_includes_wheezes_in_folds_without_a_cutoff(self):
        # One patient supplies three positives, the other supplies one.
        data = SimpleNamespace(patients=np.array([1, 1, 1, 1, 2, 2]),
                               y=np.array([1, 1, 1, 0, 0, 1]))
        folds = data.patients - 1
        z = data.y.astype(float)
        cuts = iter([{"threshold": 1.0}, None])

        def choose(train):
            return {"cutoffs": {"strict": next(cuts)}, "calibration": {}}

        report = {
            "validation": {"calibration": {"grouped": {"scores": _score_summary(z)}}},
            "stress_test": validation.nested_decisions(data, folds, z, ["strict"], choose),
        }
        result = nested_patients.summarize(data, z, folds, report)["strict"]
        self.assertEqual(result["true_positives"], 3)
        self.assertEqual(result["patients_with_wheeze_missed_entirely"], 1)
        self.assertEqual(result["mean_patient_recall"], 0.5)
        self.assertEqual(report["stress_test"]["pooled_metrics"]["strict"]["sensitivity"], 0.75)
        report["stress_test"]["pooled_confusion"]["strict"]["tp"] += 1
        with self.assertRaisesRegex(ValueError, "Pooled counts"):
            nested_patients.summarize(data, z, folds, report)

    def test_rejects_split_patients_and_single_class_fits(self):
        bad = np.arange(len(self.cycles.y)) % 2
        with self.assertRaisesRegex(ValueError, "patient-disjoint"):
            validation.nested_decisions(self.cycles, bad, self.quiet, ["strict"], None)
        self.cycles.y[:] = 1
        with self.assertRaisesRegex(ValueError, "both classes"):
            validation.cross_fit(self.inputs, self.cycles, self.cycles.devices, "cpu",
                                 supplement=self.extra)

    def test_unavailable_recorder_assignment_is_explicit_at_both_levels(self):
        self.cycles.devices[:] = "A"
        args = (self.inputs, self.cycles, self.quiet, self.extra, "cpu")
        result, folds, oof = transfer_validation.validate(*args)
        self.assertNotIn("device", result["calibration"])
        self.assertIn("two training classes", result["skipped_assignments"]["device"])
        nested = transfer_validation.stress_test(*args, folds, oof, result["cutoffs"])
        for row in nested["inner_selections"]:
            self.assertNotIn("device", row["calibration_splits"])
            self.assertEqual(row["skipped_assignments"], result["skipped_assignments"])

    def test_recording_diagnostic_reports_stable_hits_and_possible_alarms(self):
        y = np.r_[np.ones(101, int), 0]
        rows = {"grouped": np.r_[np.full(100, 5), 3, 0]}
        lower = {"grouped": np.r_[np.full(90, 5), np.full(11, 2), 0]}
        upper = {"grouped": np.r_[np.full(100, 5), 3, 3]}
        result = transfer_validation._recording_check(y, rows, lower, upper, {"threshold": 5})
        before = result["without_constraint"]["grouped"]
        self.assertEqual(before["negatives_flagged_in_any_scenario"], 1)
        self.assertEqual(result["with_constraint"]["grouped"], {
            "true_positives_retained_in_every_scenario": 90,
            "negatives_flagged_in_any_scenario": 0,
        })

    def test_omitting_a_patient_can_release_false_alarms_or_remove_support(self):
        # Each of three patients has a negative cycle. One supplies a score
        # higher than the positive scores in the other two patients.
        data = SimpleNamespace(
            patients=np.repeat([1, 2, 3], [101, 51, 51]),
            y=np.r_[0, np.ones(100), 0, np.ones(50), 0, np.ones(50)].astype(int),
        )
        scores = np.r_[4, np.full(100, 5), 1, np.full(50, 3), 1, np.full(50, 3)]
        res = transfer_validation._strict_sensitivity(data, {"grouped": scores})
        self.assertEqual(res["threshold_range"], [3, 5])
        self.assertEqual(res["pooled_confusion"]["grouped"], dict(tn=2, fp=1, fn=100, tp=100))
        self.assertEqual(res["omissions_without_cutoff"], 0)
        # An additional high negative now makes two omissions infeasible.
        scores[101] = 5
        res = transfer_validation._strict_sensitivity(data, {"grouped": scores})
        self.assertEqual(res["omissions_without_cutoff"], 2)
        self.assertEqual(res["positive_cycles_without_cutoff"], 150)
        self.assertEqual(res["pooled_confusion"]["grouped"], dict(tn=2, fp=1, fn=200, tp=0))


class TransferExperimentTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        stems = [f"{i}_1b1_Al_sc_A" for i in range(101, 113)]
        self.split = "\n".join(
            f"{stem} {'train' if i < 10 else 'test'}" for i, stem in enumerate(stems)
        )
        self.archive = self.enterContext(archive(stems))
        self.training_members = {ROOT + s + ext for s in stems[:10] for ext in (".wav", ".txt")}
        self.extra = SimpleNamespace(summary={"training_windows": 20})
        self.reference = dict(tp=1, fp=2, tn=2, fn=3)
        self.args = (self.archive, self.split, self.extra)

        def transform(signals):
            rows = np.arange(len(signals))
            return detector.Inputs(np.tile(rows[:, None], (1, 54)), {})

        def predict(inputs):
            return scores(np.where(inputs.periodic[:, 0] % 4 >= 2, 6.0, -6.0))

        self.enterContext(patch.object(detector, "transform", side_effect=transform))
        self.enterContext(patch("wheeze.joint.fit", return_value=SimpleNamespace(components=predict)))
        self.opened = self.enterContext(patch.object(self.archive, "open", wraps=self.archive.open))

    def test_no_test_members_in_training_modes_or_after_lock_mismatch(self):
        for options in ({"validation_only": True}, {"stress": True}):
            self.opened.reset_mock()
            report, predictions = transfer.run(*self.args, **options)
            self.assertIsNone(predictions)
            self.assertNotIn("test", report)
            self.assertEqual({c.args[0] for c in self.opened.call_args_list}, self.training_members)
            self.assertEqual("stress_test" in report, "stress" in options)
        self.opened.reset_mock()
        with self.assertRaisesRegex(ValueError, "Test data unopened"):
            transfer.run(*self.args, expected_selection="0" * 64)
        self.assertEqual({c.args[0] for c in self.opened.call_args_list}, self.training_members)

    def test_full_run_and_same_training_digest(self):
        training, _ = transfer.run(*self.args, validation_only=True)
        digest = training["validation"]["selection_sha256"]
        report, predictions = transfer.run(*self.args, reference=self.reference, repeats=5,
                                           expected_selection=digest)
        self.assertEqual(report["validation"], training["validation"])
        self.assertEqual(report["patient_overlap"], 0)
        self.assertEqual(report["test"]["cycles"], 8)
        for name in ("previous", "primary", "high_precision"):
            self.assertEqual(sum(report[name]["confusion"].values()), 8)
        self.assertIsNone(report["strict"])
        self.assertTrue(report["primary"]["target_check"]["all_three"])
        self.assertFalse(report["goal"]["met"])
        self.assertFalse(report["goal"]["previous_counts_reproduced"])
        self.assertIn("paired_change_95", report["primary"]["bootstrap"])
        self.assertIn("99% rule", figure(report, *predictions, transfer=True))
        ElementTree.fromstring(figure(report, *predictions, transfer=True))
        json.dumps(report, allow_nan=False)

    def test_portable_report_check_rejects_inconsistent_or_edited_results(self):
        training, _ = transfer.run(*self.args, stress=True)
        report, _ = transfer.run(*self.args, reference=self.reference, repeats=5)
        training["provenance"] = report["provenance"] = {"device": "mock"}
        self.assertEqual(len(verify(training, report)), 4)
        report["primary"]["confusion"]["tn"] += 1
        with self.assertRaisesRegex(ValueError, "Class totals"):
            verify(training, report)
        report["primary"]["confusion"]["tn"] -= 1
        report["primary"]["threshold"] += 1
        with self.assertRaisesRegex(ValueError, "Cutoff mismatch"):
            verify(training, report)
        for obj in (training, report):
            obj["validation"]["selection_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            verify(training, report)

    def test_nested_patient_report_only_refits_on_training_and_checks_scores(self):
        training, _ = transfer.run(*self.args, stress=True)
        self.opened.reset_mock()
        counts = nested_patients.run(self.archive, self.split, training, "cpu", self.extra)
        self.assertEqual({c.args[0] for c in self.opened.call_args_list}, self.training_members)
        self.assertEqual(counts["patients_with_wheeze"], 10)
        self.assertEqual(counts["primary"]["patients_with_true_positives"], 10)
        self.assertEqual(counts["strict"]["patients_with_wheeze_missed_entirely"], 10)
        self.assertEqual(counts["strict"]["most_true_positives_in_one_patient"], 0)
        training["validation"]["calibration"]["grouped"]["scores"] = {}
        with self.assertRaisesRegex(ValueError, "Grouped predictions"):
            nested_patients.run(self.archive, self.split, training, "cpu", self.extra)

    def test_post_evaluation_audit_requires_original_scores_and_ranking(self):
        report, _ = transfer.run(*self.args, reference=self.reference, repeats=5)
        result = audit_ranking.run(*self.args, "cpu", report)
        self.assertEqual(len(result["monotone_combinations"]["views"]), 6)
        self.assertEqual(result["transfer_only"]["tp_upper_bound_at_zero_fp"], 4)
        report["descriptive_ranking_limits"]["most_true_positives_at_zero_fp"] = 0
        with self.assertRaisesRegex(ValueError, "original ranking"):
            audit_ranking.run(*self.args, "cpu", report)
        report["score_summary"]["local"] = {}
        with self.assertRaisesRegex(ValueError, "Changed local"):
            audit_ranking.run(*self.args, "cpu", report)

    def test_portable_report_check_rejects_missing_folds_and_goal_inflation(self):
        training, _ = transfer.run(*self.args, stress=True)
        report, _ = transfer.run(*self.args, reference=self.reference, repeats=5)
        training["provenance"] = report["provenance"] = {"device": "mock"}
        nested = training["stress_test"]
        missing = nested["folds_without_cutoff"]["strict"]
        self.assertTrue(missing)
        fold = missing.pop()
        with self.assertRaisesRegex(ValueError, "Missing cutoff"):
            verify(training, report)
        missing.append(fold)
        goal = report["primary"]["target_check"]
        goal["all_three_at_99_percent"] = not goal["all_three_at_99_percent"]
        with self.assertRaisesRegex(ValueError, "Incorrect goal check"):
            verify(training, report)

    def test_auxiliary_diagnostic_occurs_only_after_evaluation(self):
        source = object()
        with patch.object(transfer.development, "compare", return_value={"recordings": 5}) as check:
            transfer.run(*self.args, auxiliary_source=source, validation_only=True)
            check.assert_not_called()
            report, _ = transfer.run(*self.args, auxiliary_source=source, reference=self.reference,
                                     repeats=5)
            check.assert_called_once()
            self.assertIs(check.call_args.args[0], source)
            self.assertIs(check.call_args.args[2], report["validation"])
            self.assertEqual(report["auxiliary_development"]["recordings"], 5)
            self.assertEqual(report["test"]["cycles"], 8)

    def test_only_strict_can_meet_the_goal_and_zero_calls_fail(self):
        selection = {
            "previous_primary": {"threshold": 0},
            "cutoffs": {"primary": {"threshold": -20}, "strict": {"threshold": 0},
                        "high_precision": None},
            "selection_sha256": "sample",
        }
        self.enterContext(patch.object(transfer_validation, "validate",
                                      return_value=(selection, None, None)))
        report, _ = transfer.run(*self.args, reference=self.reference, repeats=5)
        self.assertTrue(report["goal"]["met"])
        self.assertFalse(report["primary"]["target_check"]["all_three"])
        selection["cutoffs"]["strict"]["threshold"] = 20
        report, _ = transfer.run(*self.args, reference=self.reference, repeats=5)
        self.assertIsNone(report["strict"]["metrics"]["precision"])
        self.assertFalse(report["goal"]["met"])
