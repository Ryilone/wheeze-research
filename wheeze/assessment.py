"""Summarize fixed binary decisions with patients as the uncertainty unit."""

from hashlib import sha256

import numpy as np
from scipy.stats import beta
from sklearn.metrics import average_precision_score, roc_auc_score

from .experiment import _score_summary
from .metrics import confusion, decision_metrics, device_summary, difference, precision_averages


def ranking(y, scores):
    """Describe the ranking once, separately from any confirmation rules."""
    return {
        **_score_summary(scores),
        "average_precision": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
    }


def prediction_digest(scores, decisions):
    """Identify a full prediction run without exporting individual decisions."""
    # Hash the unrounded scores together with all call masks, in named order.
    # Sparse masks in isolation could reveal the locations of a few calls.
    digest = sha256(np.asarray(scores, dtype="<f8").tobytes())
    for name, mask in sorted(decisions.items()):
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(b"missing" if mask is None else np.asarray(mask, dtype=np.uint8).tobytes())
    return digest.hexdigest()


def _changed(y, calls, reference):
    """Count gains and losses on the very same cycles."""
    added, removed = calls & ~reference, reference & ~calls
    return {
        "new_detections": int((added & (y == 1)).sum()),
        "lost_detections": int((removed & (y == 1)).sum()),
        "new_false_alarms": int((added & (y == 0)).sum()),
        "removed_false_alarms": int((removed & (y == 0)).sum()),
    }


def _validate(y, calls, patients):
    if (np.ndim(y) != 1 or not np.array_equal(np.unique(y), [0, 1])
            or np.shape(patients) != y.shape or np.shape(calls) != y.shape
            or np.asarray(calls).dtype.kind != "b"):
        raise ValueError("Expected both classes, one binary decision and one patient per row")


def summarize(y, calls, patients):
    """All observations count, including every wheeze missed by a strict rule."""
    _validate(y, calls, patients)
    counts = confusion(y, calls)
    detected, per_patient = np.unique(patients[calls & (y == 1)], return_counts=True)
    return {
        "confusion": counts,
        "metrics": decision_metrics(counts),
        "calls": int(calls.sum()),
        "call_fraction": float(calls.mean()),
        "patients_with_calls": len(np.unique(patients[calls])),
        "patients_with_detections": len(detected),
        "patients_with_false_alarms": len(np.unique(patients[calls & (y == 0)])),
        "most_detections_on_one_patient": int(per_patient.max(initial=0)),
        "nonempty_zero_false_alarms": counts["tp"] > 0 and counts["fp"] == 0,
    }


def _upper(events, total):
    """One-sided 95% exact binomial upper limit for a patient-level event."""
    if not total:
        return None
    return 1.0 if events == total else float(beta.ppf(0.95, events + 1, total - events))


def _patient_counts(y, calls, membership):
    # Order is TN, FP, FN, TP. One row represents a whole patient.
    counts = np.zeros((membership.max() + 1, 4), dtype=np.int64)
    np.add.at(counts, (membership, 2 * y.astype(int) + calls), 1)
    return counts


def _samples(counts):
    return [decision_metrics(dict(zip(("tn", "fp", "fn", "tp"), map(int, row))))
            for row in counts]


def _intervals(samples):
    intervals = {}
    for name in samples[0]:
        values = [m[name] for m in samples if m[name] is not None]
        intervals[name] = np.quantile(values, [0.025, 0.975]).tolist() if values else None
    return intervals


def bootstrap(y, calls, patients, *, reference=None, repeats=2000, seed=42):
    """Resample patients with all their decisions. Use the same draws for both models."""
    _validate(y, calls, patients)
    people, membership = np.unique(patients, return_inverse=True)
    rng = np.random.default_rng(seed)
    draw = rng.integers(len(people), size=(repeats, len(people)))
    totals = _patient_counts(y, calls, membership)[draw].sum(axis=1)
    usable = (totals[:, :2].sum(1) > 0) & (totals[:, 2:].sum(1) > 0)
    if not usable.any():
        raise ValueError("No resamples had both classes")
    samples = _samples(totals[usable])
    intervals = _intervals(samples)
    # The empirical bootstrap cannot invent an error that never occurred.
    # A collapsed [1, 1] precision interval would be misleading.
    boundary = not (calls & (y == 0)).any() or not (calls & (y == 1)).any()
    if boundary:
        intervals["precision"] = None
    result = {
        "seed": seed, "draws": repeats, "draws_with_both_classes": len(samples),
        "draws_with_precision": sum(m["precision"] is not None for m in samples),
        "percentile_95": intervals,
        "precision_interval_suppressed_at_boundary": boundary,
    }
    if reference is not None:
        _validate(y, reference, patients)
        other = _patient_counts(y, reference, membership)[draw].sum(axis=1)
        changes = [difference(a, b) for a, b in zip(samples, _samples(other[usable]))]
        result["paired_change_95"] = _intervals(changes)
        result["draws_with_both_precisions"] = sum(m["precision"] is not None for m in changes)
        if boundary or not (reference & (y == 0)).any() or not (reference & (y == 1)).any():
            result["paired_change_95"]["precision"] = None
    return result


def assess(examples, calls, *, reference=None, repeats=2000):
    """Evaluate the observed calls. The exact bounds concern patients, not cycle PPV."""
    y, patients = examples.y, examples.patients
    row = summarize(y, calls, patients)
    ids, membership = np.unique(patients, return_inverse=True)
    table = _patient_counts(y, calls, membership)
    positive = table[:, 2:].sum(axis=1)
    affected = positive > 0
    false_alarms = row["patients_with_false_alarms"]
    row.update({
        "precision_averages": precision_averages(row["confusion"]),
        "patients_with_wheeze_missed_entirely": int(affected.sum()) - row["patients_with_detections"],
        "mean_patient_recall": float(np.mean(table[affected, 3] / positive[affected])),
        "patient_call_fraction": row["patients_with_calls"] / len(ids),
        "observations_per_patient_min_median_max": np.quantile(
            table.sum(1), [0, 0.5, 1]
        ).tolist(),
        "any_false_alarm_per_patient_upper_95": {
            "all_patients": _upper(false_alarms, len(ids)),
            "patients_with_calls": _upper(false_alarms, row["patients_with_calls"]),
        },
        "bootstrap": bootstrap(y, calls, patients, reference=reference, repeats=repeats),
    })
    if reference is not None:
        row["changed_calls"] = _changed(y, calls, reference)
        row["change_from_reference"] = difference(
            row["metrics"], decision_metrics(confusion(y, reference))
        )
    return row


def device_counts(examples, calls):
    """Report counts by recorder only for ICBHI cycles."""
    return device_summary(examples.y, examples.patients, examples.devices, calls)
