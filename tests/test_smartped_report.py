"""Exercise the public report checker on invented results of the published size."""

import copy
import json
import unittest

import numpy as np

from examples import verify_smartped
from smartped import data, experiment, record


def fixture(empty=False, false_only=False):
    rng = np.random.default_rng(1548)
    children, folds = [], []
    offset = 0
    for k, (people, size) in enumerate(data.FOLDS, 1):
        children.extend(np.arange(size) % people + offset)
        folds.extend([k] * size)
        offset += people
    y = rng.integers(0, 2, len(folds))
    cohort = data.Cohort(y, np.array(children), np.array(folds), None)
    scores = {k: rng.normal(size=len(y)) for k in ("baseline", "primary", "format")}
    calls = {name: scores[name] >= .5 for name in ("baseline", "primary")}
    calls["strict"] = calls["primary"] & (y == (0 if false_only else 1)) & (
        np.arange(len(y)) < (0 if empty else 30))
    settings = [dict(baseline=.5, primary=.5, strict_margins=[1.] * 4) for _ in range(5)]
    result = experiment.summarize(cohort, scores, calls, settings)
    result.update(plan=record.manifest(), plan_sha256=record.fingerprint())
    return json.loads(json.dumps(result, allow_nan=False))


class ReportTests(unittest.TestCase):
    def test_sparse_success_and_empty_predictions(self):
        some, empty = fixture(), fixture(True)
        self.assertEqual(verify_smartped.verify(some)["strict"][0], 1.)
        self.assertTrue(some["strict_nonempty_zero_fp"])
        self.assertIsNone(verify_smartped.verify(empty)["strict"][0])
        self.assertFalse(empty["strict_nonempty_zero_fp"])

    def test_preserving_net_changes_cannot_hide_impossible_paired_counts(self):
        for offset in (1000, -1000):
            report = fixture()
            change = report["decisions"]["primary"]["change_from_baseline"]
            change["new_detections"] += offset
            change["lost_detections"] += offset
            with self.subTest(offset=offset), self.assertRaisesRegex(ValueError, "paired changes"):
                verify_smartped.verify(report)

    def test_multiple_false_calls_allowed_only_within_one_strict_fold(self):
        report = fixture(false_only=True)
        self.assertEqual(verify_smartped.verify(report)["strict"][0], 0)
        self.assertGreater(report["decisions"]["strict"]["confusion"]["fp"], 1)
        for f, adjustment in zip(report["folds"], (-1, 1)):
            f["confusion"]["strict"]["fp"] += adjustment
            f["confusion"]["strict"]["tn"] -= adjustment
        with self.assertRaisesRegex(ValueError, "reciprocal"):
            verify_smartped.verify(report)

    def test_no_calls_cannot_produce_precision_draws_or_nonzero_recall(self):
        for name in ("precision", "recall", "mean_patient_recall", "f1"):
            report = fixture(empty=True)
            item = report["decisions"]["strict"]["bootstrap"]["percentile_95"][name]
            if name == "precision":
                item["valid_draws"] = 1
            else:
                item.update(interval_95=[.2, .5], zero_width=False)
            with self.subTest(name=name), self.assertRaises(ValueError):
                verify_smartped.verify(report)

    def test_detection_in_two_folds_requires_two_children(self):
        report = fixture()
        for f in report["folds"][:2]:
            f["confusion"]["strict"].update(tp=1, fn=f["positives"] - 1)
        row = report["decisions"]["strict"]
        row.update(patients_with_detections=1, mean_patient_recall=.001, most_detections_on_one_patient=2)
        with self.assertRaisesRegex(ValueError, "fold counts"):
            verify_smartped._coverage(row, report["cohort"], report["folds"],
                                      [f["confusion"]["strict"] for f in report["folds"]])

    def test_tampering_breaks_audit(self):
        reference = fixture()
        for path, value in (
            (["plan_sha256"], "0" * 64),
            (["predictions_sha256"], "broken"),
            (["training_patient_overlap"], 1),
            (["cohort", "recordings"], 1499),
            (["folds", 0, "recordings"], 400),
            (["folds", 0, "confusion", "strict", "fp"], 2),
            (["folds", 0, "thresholds", "strict_margins"], [None] * 4),
            (["decisions", "primary", "metrics", "sensitivity"], 1),
            (["decisions", "primary", "mean_patient_recall"], 1),
            (["decisions", "primary", "precision_averages", "macro"], 1),
            (["decisions", "strict", "most_detections_on_one_patient"], 0),
            (["decisions", "strict", "change_from_baseline", "metrics", "accuracy"], 1),
            (["decisions", "primary", "change_from_baseline", "mean_patient_recall"], 1),
            (["decisions", "strict", "goal", "precision_100_percent"], False),
            (["decisions", "strict", "any_false_alarm_patient_risk_upper_95", "all_patients"], 1),
            (["decisions", "strict", "bootstrap", "percentile_95", "precision", "interval_95"], [1, 1]),
            (["ranking", "format", "pair_weighted_roc_auc"], .01),
            (["strict_nonempty_zero_fp"], False),
        ):
            doc = copy.deepcopy(reference)
            row = doc
            for key in path[:-1]:
                row = row[key]
            row[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                verify_smartped.verify(doc)
