"""Training-only calibration across complete sets of out-of-fold predictions."""

from collections.abc import Mapping
from numbers import Integral

import numpy as np

from .operating import _fold_floors, strict_across_splits


def _ids(values):
    ids = np.asarray(values)
    if ids.dtype.kind == "O":
        ids = np.asarray(ids.tolist())
    if (ids.ndim != 1 or not ids.size or np.ma.is_masked(values)
            or ids.dtype.kind not in "biufSUT"
            or (ids.dtype.kind == "f" and not np.isfinite(ids).all())):
        raise ValueError("Expected a nonempty vector of patient or fold IDs")
    return ids


def _finite(values, shape):
    array = np.asarray(values)
    if (array.shape != shape or array.dtype.kind not in "biuf"
            or np.ma.is_masked(values) or not np.isfinite(array).all()):
        raise ValueError(f"Expected finite real values of shape {shape}")
    return array.astype(float, copy=False)


def tone_folds(patients, periodic, n_folds=5):
    """Order whole patients by median sustained tone, balancing cycle counts.

    This label-free assignment is a training stress test. Equal patient medians
    stay together, and equally close cumulative cycle counts favor the lower cut.
    """
    patients = _ids(patients)
    periodic = _finite(periodic, (len(patients), 54))
    if not isinstance(n_folds, Integral) or n_folds < 2:
        raise ValueError("Expected at least two folds")
    n_folds = int(n_folds)

    # Smoothed contrast maxima from the three 18-feature periodicity banks.
    tone = periodic[:, [13, 31, 49]].mean(axis=1)
    ids, membership = np.unique(patients, return_inverse=True)
    medians = [np.median(tone[membership == i]) for i in range(len(ids))]
    levels, ranks = np.unique(medians, return_inverse=True)
    if len(levels) < n_folds:
        raise ValueError("Need at least one distinct patient median per fold")

    cycle_ranks = ranks[membership]
    prefix = np.bincount(cycle_ranks).cumsum()
    cuts = []
    for k in range(1, n_folds):
        # Reserve at least one distinct level for each remaining fold.
        first = cuts[-1] + 1 if cuts else 1
        last = len(levels) - (n_folds - k)
        candidates = np.arange(first, last + 1)
        distance = np.abs(n_folds * prefix[candidates - 1] - k * len(patients))
        cuts.append(int(candidates[distance.argmin()]))
    return np.searchsorted(cuts, cycle_ranks, side="right")


def _performance(y, rows, thresholds):
    """Compute counts per assignment, keeping ties together at every cutoff."""
    detections, correct, precision = [], [], []
    for scores in rows:
        pos, neg = np.sort(scores[y == 1]), np.sort(scores[y == 0])
        # All scores equal to the cutoff enter together. A row with no calls
        # fails the recall floor and cannot qualify for any operating point.
        tp = len(pos) - np.searchsorted(pos, thresholds)
        tn = np.searchsorted(neg, thresholds)
        detections.append(tp)
        correct.append(tp + tn)
        precision.append(tp / np.maximum(tp + len(neg) - tn, 1))
    return np.stack(detections), np.stack(correct), np.stack(precision)


def _gains(y, detections, correct, reference):
    """Compare each assignment with its own reference calls on the same rows."""
    before = np.asarray(reference)
    if (before.shape != (len(detections), len(y)) or before.dtype.kind != "b"
            or np.ma.is_masked(reference)):
        raise ValueError("Expected binary reference calls for every cycle and assignment")
    prev_tp = before[:, y == 1].sum(axis=1, keepdims=True)
    prev_correct = (before == y).sum(axis=1, keepdims=True)
    return (detections - prev_tp).min(axis=0), (correct - prev_correct).min(axis=0)


def _patient_recall(y, scores, patients, thresholds):
    """Mean sensitivity among patients with wheezes, each patient weighted equally."""
    positive = y == 1
    values = scores[positive]
    _, patient_index, counts = np.unique(
        patients[positive], return_inverse=True, return_counts=True
    )
    # One patient contributes total weight one, regardless of cycle count.
    weights = 1.0 / counts[patient_index]
    order = np.argsort(-values)
    prefix = np.r_[0.0, np.cumsum(weights[order])]
    # Include the entire tied group for a score >= threshold decision.
    n = np.searchsorted(-values[order], -thresholds, side="right")
    return np.clip(prefix[n] / len(counts), 0, 1)


def choose(y, score_rows, folds, *, patients=None, strict_upper=None,
           reference_calls=None):
    """Select shared inclusive cutoffs, returning None for infeasible rules.

    Every named row must score the same training cycles in label order. Only
    the grouped row has per-fold floors. Every row has its own pooled checks.
    The transfer experiment also supplies patients to protect mean recall.
    Only the strict rule tests negatives under the missing-recording scenario.
    With a comparator, prioritize the worst gain in true detections or total
    correct classifications before the usual precision and recall tie-breaks.
    """
    folds = _ids(folds)
    if np.unique(folds).size < 2:
        raise ValueError("Expected at least two grouped folds")
    y = _finite(y, folds.shape)
    if not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Expected a vector containing both binary classes")
    if (not isinstance(score_rows, Mapping) or "grouped" not in score_rows
            or any(not isinstance(name, str) or not name for name in score_rows)):
        raise ValueError("Expected named score vectors including 'grouped'")
    scores = {name: _finite(values, y.shape) for name, values in score_rows.items()}
    rows = np.stack(list(scores.values()))
    upper = None
    if strict_upper is not None:
        if not isinstance(strict_upper, Mapping) or strict_upper.keys() != scores.keys():
            raise ValueError("Expected recording bounds for every assignment")
        upper = np.stack([_finite(strict_upper[name], y.shape) for name in scores])
    thresholds = np.unique(rows)
    fold_recall, fold_accuracy = _fold_floors(y, scores["grouped"], folds, thresholds)
    by_assignment = _performance(y, rows, thresholds)
    tp, correct, precision = (arr.min(axis=0) for arr in by_assignment)
    gains = None
    if reference_calls is not None:
        if not isinstance(reference_calls, Mapping) or reference_calls.keys() != scores.keys():
            raise ValueError("Expected reference calls for every assignment")
        gains = _gains(y, *by_assignment[:2], [reference_calls[k] for k in scores])
    positives = np.count_nonzero(y)
    patient_recall = None
    if patients is not None:
        patients = _ids(patients)
        if patients.shape != y.shape:
            raise ValueError("Expected one patient per cycle")
        patient_recall = np.minimum.reduce([
            _patient_recall(y, row, patients, thresholds) for row in rows
        ])

    def point(i):
        result = {
            "threshold": float(thresholds[i]),
            "minimum_sensitivity_across_splits": float(tp[i] / positives),
            "minimum_precision_across_splits": float(precision[i]),
            "minimum_accuracy_across_splits": float(correct[i] / len(y)),
        }
        if patient_recall is not None:
            result["minimum_mean_patient_sensitivity"] = float(patient_recall[i])
        return result

    eligible = (
        (100 * tp >= 80 * positives) & (100 * correct >= 78 * len(y))
        & (fold_recall >= 0.60) & (fold_accuracy >= 0.75)
    )
    if patient_recall is not None:
        # Allow for roundoff when summing fractional weights at the floor.
        eligible &= patient_recall >= 0.60 - 1e-12
    candidates = np.flatnonzero(eligible)
    primary = None
    if candidates.size:
        # Lexsort's last key has priority. Keep both gain measures in counts.
        keys = [thresholds, tp, precision]
        if gains is not None:
            keys.append(np.minimum(*gains))
        order = np.lexsort([key[candidates] for key in keys])
        best = candidates[order[-1]]
        primary = point(best)
        if gains is not None:
            primary["minimum_extra_detections"] = int(gains[0][best])
            primary["minimum_extra_correct"] = int(gains[1][best])

    def strict_point(conservative):
        result = strict_across_splits(
            y, rows, conservative=conservative, negative_upper=upper if conservative else None
        )
        if result is None:
            return None
        return point(np.searchsorted(thresholds, result["threshold"]))

    return {
        "primary": primary,
        "strict": strict_point(conservative=True),
        "high_precision": strict_point(conservative=False),
    }
