"""Evaluate a frozen pair of event detectors, keeping all missed wheezes in scope."""

from dataclasses import dataclass

import numpy as np

from wheeze import assessment, goal, metrics, spr

from . import model, uncertainty
from .validation import RULES


@dataclass(repr=False)
class Predictions:
    patients: np.ndarray
    scores: dict
    calls: dict

    def fingerprints(self):
        return {name: assessment.prediction_digest(self.scores[name], self.calls[name])
                for name in model.MODELS}


def _profile(y, patients, positive, years, other, repeats):
    """Report concentration, child-level failures and uncertainty on the same calls."""
    row = assessment.summarize(y, positive, patients)
    ids, membership = np.unique(patients, return_inverse=True)
    table = assessment._patient_counts(y, positive, membership)
    count = table[:, 2:].sum(1)
    affected = count > 0
    false = row["patients_with_false_alarms"]
    row.update({
        "precision_averages": metrics.precision_averages(row["confusion"]),
        "patients_with_wheeze_missed_entirely": int(affected.sum()) - row["patients_with_detections"],
        "mean_patient_recall": float(np.mean(table[affected, 3] / count[affected])),
        "most_false_alarms_on_one_patient": int(table[:, 1].max()),
        "any_false_alarm_per_patient_upper_95": {
            "all_patients": assessment._upper(false, len(ids)),
            "patients_with_calls": assessment._upper(false, row["patients_with_calls"]),
        },
        "bootstrap": uncertainty.bootstrap(y, positive, patients, years,
                                           reference=other, repeats=repeats),
    })
    if other is not None:
        row["changed_calls"] = assessment._changed(y, positive, other)
        row["change_from_reference"] = metrics.difference(
            row["metrics"], metrics.decision_metrics(metrics.confusion(y, other)))
    return row


def paired(y, patients, years, calls, *, repeats=10000):
    """Compare like rules in pairs. Both numerical goals use the reference primary."""
    primary = metrics.confusion(y, calls["reference"]["primary"])
    rows = {}
    for name in model.MODELS:
        rows[name] = {}
        for rule in RULES:
            other = None if name == "reference" else calls["reference"][rule]
            row = _profile(y, patients, calls[name][rule], years, other, repeats)
            row["goal_vs_reference_primary"] = goal.check(row["confusion"], primary)
            rows[name][rule] = row
    ordinary = rows["challenger"]["primary"]
    limits = ordinary["bootstrap"]["paired_change_95"]
    return {
        "decisions": rows,
        "both_lower_endpoints_positive": all(limits[k][0] > 0 for k in ("sensitivity", "accuracy")),
        "strict_more_detections": (rows["challenger"]["strict"]["confusion"]["tp"]
                                   > rows["reference"]["strict"]["confusion"]["tp"]),
    }


def summarize(predictions, labels, *, repeats=10000):
    """Pool events with their natural prevalence, retaining release strata for resampling."""
    if not predictions or predictions.keys() != labels.keys():
        raise ValueError("Expected every release to have both predictions and labels")
    years = list(predictions)
    lengths = [len(predictions[k].patients) for k in years]
    if any(len(labels[k][0]) != size or len(labels[k][1]) != size
           for k, size in zip(years, lengths, strict=True)):
        raise ValueError("Event count changed between prediction and evaluation")

    def join(fn):
        return np.concatenate([fn(predictions[k]) for k in years])

    patients = join(lambda p: p.patients)
    strata = np.repeat(years, lengths)
    kind = np.concatenate([labels[k][0] for k in years])
    y = np.concatenate([labels[k][1] for k in years])
    if not np.array_equal(y, np.isin(kind, sorted(spr.POSITIVE))) or not set(kind) <= spr.KNOWN:
        raise ValueError("Inconsistent event labels")
    calls = {name: {rule: join(lambda p: p.calls[name][rule]) for rule in RULES}
             for name in model.MODELS}
    result = paired(y, patients, strata, calls, repeats=repeats)
    result["test"] = {
        "events": len(y), "positive_events": int(y.sum()), "prevalence": float(y.mean()),
        "patients_with_events": len(np.unique(patients)),
        "patients_with_wheeze": len(np.unique(patients[y == 1])),
    }
    result["always_negative"] = metrics.decision_metrics(metrics.confusion(y, np.zeros(len(y), bool)))
    result["ranking"] = {}
    result["predictions_sha256"] = {}
    for name in model.MODELS:
        scores = join(lambda p: p.scores[name])
        result["ranking"][name] = assessment.ranking(y, scores)
        result["predictions_sha256"][name] = assessment.prediction_digest(scores, calls[name])
        for rule, mask in calls[name].items():
            result["decisions"][name][rule]["by_event_type"] = {
                label: {"events": int((kind == label).sum()), "calls": int(mask[kind == label].sum())}
                for label in sorted(spr.KNOWN)
            }
    return result
