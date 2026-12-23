"""Pooled replication results on small synthetic cohorts. No study data is read."""

import unittest

import numpy as np

from replication import results
from wheeze import spr

REPEATS = 200

# patient, kind, then calls: reference primary/strict, challenger primary/strict
COHORT = {
    "2022": [
        (1, "Wheeze", 1, 1, 1, 1),
        (1, "Wheeze", 1, 0, 1, 1),
        (1, "Normal", 1, 0, 0, 0),
        (2, "Wheeze+Crackle", 0, 0, 1, 0),
        (2, "Normal", 0, 0, 0, 0),
    ],
    "2023": [
        (11, "Wheeze", 0, 0, 0, 0),
        (11, "Fine Crackle", 0, 0, 1, 0),
        (11, "Normal", 0, 0, 0, 0),
        (12, "Rhonchi", 1, 0, 1, 0),
        (12, "Stridor", 0, 0, 0, 0),
        (12, "Normal", 0, 0, 0, 0),
        (13, "Coarse Crackle", 0, 0, 0, 0),
        (13, "Normal", 0, 0, 0, 0),
    ],
}


def inputs(cohort=COHORT):
    """Challenger scores rank every wheeze first. Reference scores are all tied."""
    predictions, labels = {}, {}
    for year, rows in cohort.items():
        patients, kind, *masks = map(np.array, zip(*rows))
        y = np.isin(kind, sorted(spr.POSITIVE)).astype(np.int8)
        rp, rs, cp, cs = (mask.astype(bool) for mask in masks)
        predictions[year] = results.Predictions(
            patients=patients,
            scores={"reference": np.full(len(y), 0.5), "challenger": 0.1 + 0.8 * y},
            calls={"reference": {"primary": rp, "strict": rs},
                   "challenger": {"primary": cp, "strict": cs}},
        )
        labels[year] = (kind, y)
    return predictions, labels


def evaluate(cohort=COHORT):
    return results.summarize(*inputs(cohort), repeats=REPEATS)


def pair(primary, strict=(0, 0), reference=(50, 5), reference_strict=(1, 0)):
    """Compare chosen (TP, FP) counts among 100 wheezes and 10 other events."""
    y = np.repeat([1, 0], [100, 10])

    def mask(counts):
        tp, fp = counts
        return np.r_[np.arange(100) < tp, np.arange(10) < fp]

    # Five patients per year, each with ten wheezes and one other event.
    patients = np.r_[np.arange(100) % 10, np.arange(10)]
    calls = {"reference": {"primary": mask(reference), "strict": mask(reference_strict)},
             "challenger": {"primary": mask(primary), "strict": mask(strict)}}
    return results.paired(y, patients, np.where(patients < 5, "2022", "2023"), calls,
                          repeats=REPEATS)


class PooledTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = evaluate()
        cls.primary = cls.result["decisions"]["challenger"]["primary"]
        cls.strict = cls.result["decisions"]["challenger"]["strict"]

    def test_confusions_and_metrics(self):
        decisions = self.result["decisions"]
        self.assertEqual(decisions["reference"]["primary"]["confusion"],
                         {"tn": 7, "fp": 2, "fn": 2, "tp": 2})
        self.assertEqual(self.primary["confusion"], {"tn": 7, "fp": 2, "fn": 1, "tp": 3})
        for name, value in {"precision": 3 / 5, "sensitivity": 3 / 4,
                            "specificity": 7 / 9, "accuracy": 10 / 13}.items():
            self.assertAlmostEqual(self.primary["metrics"][name], value)
        self.assertEqual(self.result["test"], {
            "events": 13, "positive_events": 4, "prevalence": 4 / 13,
            "patients_with_events": 5, "patients_with_wheeze": 3,
        })

    def test_pooled_events_are_not_an_average_of_years(self):
        annual = [evaluate({year: rows})["decisions"]["challenger"]["primary"]
                  for year, rows in COHORT.items()]
        for cell, total in self.primary["confusion"].items():
            self.assertEqual(sum(row["confusion"][cell] for row in annual), total)
        recalls = [row["metrics"]["sensitivity"] for row in annual]
        self.assertEqual(recalls, [1.0, 0.0])
        self.assertEqual(self.primary["metrics"]["sensitivity"], 0.75)
        self.assertNotEqual(self.primary["metrics"]["sensitivity"], np.mean(recalls))

    def test_patient_failure_modes(self):
        expected = {
            "patients_with_calls": 4, "patients_with_detections": 2,
            "patients_with_false_alarms": 2, "patients_with_wheeze_missed_entirely": 1,
            "most_detections_on_one_patient": 2, "most_false_alarms_on_one_patient": 1,
        }
        self.assertEqual({key: self.primary[key] for key in expected}, expected)
        # Patient recalls are 1, 1 and 0. This differs from the event recall of 3/4.
        self.assertAlmostEqual(self.primary["mean_patient_recall"], 2 / 3)

    def test_false_alarm_limit_counts_patients(self):
        limits = self.strict["any_false_alarm_per_patient_upper_95"]
        self.assertAlmostEqual(limits["all_patients"], 1 - 0.05 ** (1 / 5))
        self.assertAlmostEqual(limits["patients_with_calls"], 0.95)

    def test_paired_changes(self):
        self.assertNotIn("changed_calls", self.result["decisions"]["reference"]["primary"])
        self.assertEqual(self.primary["changed_calls"], {
            "new_detections": 1, "lost_detections": 0,
            "new_false_alarms": 1, "removed_false_alarms": 1,
        })
        # Strict calls are compared with strict calls, not with the reference primary.
        self.assertEqual(self.strict["changed_calls"], {
            "new_detections": 1, "lost_detections": 0,
            "new_false_alarms": 0, "removed_false_alarms": 0,
        })
        self.assertAlmostEqual(self.primary["change_from_reference"]["sensitivity"], 0.25)
        self.assertAlmostEqual(self.primary["change_from_reference"]["accuracy"], 1 / 13)

    def test_counts_by_event_type(self):
        counts = self.primary["by_event_type"]
        self.assertEqual(counts, {
            "Wheeze": {"events": 3, "calls": 2}, "Wheeze+Crackle": {"events": 1, "calls": 1},
            "Fine Crackle": {"events": 1, "calls": 1}, "Coarse Crackle": {"events": 1, "calls": 0},
            "Rhonchi": {"events": 1, "calls": 1}, "Stridor": {"events": 1, "calls": 0},
            "Normal": {"events": 5, "calls": 0},
        })
        self.assertEqual(sum(row["calls"] for row in counts.values()), self.primary["calls"])
        absent = evaluate({"2022": COHORT["2022"]})["decisions"]["challenger"]["primary"]
        self.assertEqual(absent["by_event_type"]["Stridor"], {"events": 0, "calls": 0})

    def test_ranking_and_always_negative_baseline(self):
        ranking = self.result["ranking"]
        self.assertAlmostEqual(ranking["challenger"]["average_precision"], 1)
        self.assertAlmostEqual(ranking["challenger"]["roc_auc"], 1)
        self.assertAlmostEqual(ranking["reference"]["average_precision"], 4 / 13)
        self.assertAlmostEqual(ranking["reference"]["roc_auc"], 0.5)
        baseline = self.result["always_negative"]
        self.assertIsNone(baseline["precision"])
        self.assertEqual(baseline["sensitivity"], 0)
        self.assertAlmostEqual(baseline["accuracy"], 9 / 13)

    def test_fingerprints_cover_scores_and_calls(self):
        predictions, labels = inputs({"2022": COHORT["2022"]})
        before = predictions["2022"].fingerprints()
        result = results.summarize(predictions, labels, repeats=REPEATS)
        self.assertEqual(result["predictions_sha256"], before)
        predictions["2022"].calls["challenger"]["strict"][0] ^= True
        after = predictions["2022"].fingerprints()
        self.assertEqual(after["reference"], before["reference"])
        self.assertNotEqual(after["challenger"], before["challenger"])


class PatientUnitTests(unittest.TestCase):
    def test_repeating_events_adds_no_certainty(self):
        original = evaluate()["decisions"]["challenger"]["primary"]
        tripled = evaluate({year: rows * 3 for year, rows in COHORT.items()})
        tripled = tripled["decisions"]["challenger"]["primary"]
        self.assertEqual(tripled["confusion"]["tp"], 3 * original["confusion"]["tp"])
        self.assertEqual(tripled["bootstrap"], original["bootstrap"])
        limit = "any_false_alarm_per_patient_upper_95"
        self.assertEqual(tripled[limit], original[limit])

    def test_each_year_keeps_its_patient_count(self):
        # One patient per year holds one class, so an unstratified draw could lose a class.
        result = evaluate({"2022": [(1, "Wheeze", 1, 0, 1, 1)],
                           "2023": [(2, "Normal", 0, 0, 0, 0)]})
        row = result["decisions"]["challenger"]["primary"]["bootstrap"]
        self.assertEqual(row["draws_with_both_classes"], REPEATS)
        self.assertEqual(row["percentile_95"]["accuracy"], [1, 1])

    def test_patient_in_two_years_is_rejected(self):
        shared = {"2022": COHORT["2022"], "2023": [(1, *row[1:]) for row in COHORT["2023"]]}
        with self.assertRaisesRegex(ValueError, "exactly one release year"):
            evaluate(shared)


class GoalTests(unittest.TestCase):
    def goal(self, primary):
        return pair(primary)["decisions"]["challenger"]["primary"]["goal_vs_reference_primary"]

    def test_precision_boundaries(self):
        cases = {
            # (TP, FP): (at least 99%, exactly 100%)
            (98, 1): (False, False), (99, 1): (True, False),
            (100, 1): (True, False), (99, 0): (True, True),
        }
        for counts, (high, perfect) in cases.items():
            with self.subTest(counts=counts):
                goal = self.goal(counts)
                self.assertTrue(goal["higher_recall"] and goal["higher_accuracy"])
                self.assertIs(goal["precision_at_least_99_percent"], high)
                self.assertIs(goal["all_three_at_99_percent"], high)
                self.assertIs(goal["precision_100_percent"], perfect)
                self.assertIs(goal["all_three"], perfect)

    def test_perfect_precision_does_not_hide_lost_recall(self):
        goal = self.goal((49, 0))
        self.assertTrue(goal["precision_100_percent"] and goal["higher_accuracy"])
        self.assertFalse(goal["higher_recall"])
        self.assertFalse(goal["all_three"])
        self.assertFalse(goal["all_three_at_99_percent"])

    def test_ties_are_not_improvements(self):
        result = pair((50, 5))
        for name in ("reference", "challenger"):
            goal = result["decisions"][name]["primary"]["goal_vs_reference_primary"]
            self.assertFalse(goal["higher_recall"] or goal["higher_accuracy"])
        self.assertFalse(result["both_lower_endpoints_positive"])

    def test_strict_goal_uses_the_reference_primary(self):
        result = pair((60, 5), strict=(40, 0), reference_strict=(30, 0))
        row = result["decisions"]["challenger"]["strict"]
        self.assertTrue(result["strict_more_detections"])
        self.assertEqual(row["changed_calls"]["new_detections"], 10)
        self.assertFalse(row["goal_vs_reference_primary"]["higher_recall"])
        self.assertFalse(pair((60, 5), strict=(30, 0),
                              reference_strict=(30, 0))["strict_more_detections"])

    def test_lower_endpoints_need_gains_across_patients(self):
        # Every patient gains one wheeze, so every paired draw improves.
        self.assertTrue(pair((60, 5))["both_lower_endpoints_positive"])
        # One patient holds the only gain. Many draws leave that patient out.
        concentrated = pair((51, 5))
        goal = concentrated["decisions"]["challenger"]["primary"]["goal_vs_reference_primary"]
        self.assertTrue(goal["higher_recall"] and goal["higher_accuracy"])
        self.assertFalse(concentrated["both_lower_endpoints_positive"])


class PrecisionBoundaryTests(unittest.TestCase):
    def test_no_calls(self):
        row = pair((0, 0))["decisions"]["challenger"]["primary"]
        self.assertEqual(row["confusion"], {"tn": 10, "fp": 0, "fn": 100, "tp": 0})
        self.assertEqual(row["calls"], 0)
        self.assertFalse(row["nonempty_zero_false_alarms"])
        self.assertIsNone(row["metrics"]["precision"])
        self.assertIsNone(row["precision_averages"]["wheeze"])
        self.assertIsNone(row["change_from_reference"]["precision"])
        self.assertEqual(row["patients_with_wheeze_missed_entirely"], 10)
        self.assertEqual(row["mean_patient_recall"], 0)
        self.assertEqual(row["changed_calls"]["lost_detections"], 50)
        limits = row["any_false_alarm_per_patient_upper_95"]
        self.assertIsNone(limits["patients_with_calls"])
        goal = row["goal_vs_reference_primary"]
        self.assertFalse(goal["precision_at_least_99_percent"] or goal["precision_100_percent"])
        self.assertEqual(row["bootstrap"]["draws_with_precision"], 0)
        self.assertEqual(row["bootstrap"]["draws_with_both_precisions"], 0)
        self.assertIsNone(row["bootstrap"]["percentile_95"]["precision"])

    def test_collapsed_precision_intervals_are_suppressed(self):
        for counts in ((60, 0), (0, 5)):
            with self.subTest(counts=counts):
                row = pair(counts)["decisions"]["challenger"]["primary"]
                self.assertEqual(row["metrics"]["precision"], float(counts[0] > 0))
                self.assertTrue(row["bootstrap"]["precision_interval_suppressed_at_boundary"])
                for field in ("percentile_95", "paired_change_95"):
                    self.assertIsNone(row["bootstrap"][field]["precision"])
                    self.assertIsNotNone(row["bootstrap"][field]["sensitivity"])

    def test_reference_boundary_only_suppresses_the_paired_interval(self):
        row = pair((60, 5), reference=(50, 0))["decisions"]["challenger"]["primary"]["bootstrap"]
        self.assertFalse(row["precision_interval_suppressed_at_boundary"])
        self.assertIsNotNone(row["percentile_95"]["precision"])
        self.assertIsNone(row["paired_change_95"]["precision"])


class InputTests(unittest.TestCase):
    def rejects(self, message, predictions, labels):
        with self.assertRaisesRegex(ValueError, message):
            results.summarize(predictions, labels, repeats=REPEATS)

    def test_missing_releases(self):
        predictions, labels = inputs()
        self.rejects("every release", {}, {})
        self.rejects("every release", predictions, {"2022": labels["2022"]})

    def test_changed_event_count(self):
        predictions, labels = inputs()
        kind, y = labels["2023"]
        for changed in ((kind[:-1], y), (kind, y[:-1])):
            self.rejects("Event count", predictions, {**labels, "2023": changed})

    def test_inconsistent_or_unknown_labels(self):
        predictions, labels = inputs()
        kind, y = labels["2023"]
        self.rejects("Inconsistent", predictions, {**labels, "2023": (kind, 1 - y)})
        unknown = np.where(kind == "Stridor", "Unknown", kind)
        self.rejects("Inconsistent", predictions, {**labels, "2023": (unknown, y)})


if __name__ == "__main__":
    unittest.main()
