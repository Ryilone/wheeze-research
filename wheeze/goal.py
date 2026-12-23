"""Pooled wheeze goals for the next detector against the frozen v2 primary result."""

from collections.abc import Mapping
from numbers import Integral
from types import MappingProxyType

import numpy as np
from sklearn.metrics import confusion_matrix_at_thresholds

from .metrics import target_check


REFERENCE = MappingProxyType(dict(tp=373, fp=426, tn=1841, fn=233))


def _counts(row):
    if not isinstance(row, Mapping) or row.keys() != REFERENCE.keys():
        raise ValueError("Expected tp, fp, tn and fn counts")
    if any(isinstance(n, bool) or not isinstance(n, Integral) or n < 0 for n in row.values()):
        raise ValueError("Counts must be nonnegative integers")
    row = {key: int(value) for key, value in row.items()}
    if row["tp"] + row["fn"] == 0 or row["tn"] + row["fp"] == 0:
        raise ValueError("Comparison requires both binary classes")
    return row


def check(counts, reference=REFERENCE):
    """Check one pooled prediction set. The primary goal requires 100% precision."""
    counts, reference = _counts(counts), _counts(reference)
    comparison = target_check(counts, reference)
    perfect = counts["tp"] > 0 and counts["fp"] == 0
    return {
        **comparison,
        "precision_100_percent": perfect,
        "all_three_at_99_percent": comparison["all_three"],
        "all_three": perfect and comparison["higher_recall"] and comparison["higher_accuracy"],
    }


def ranking(y, scores, reference=REFERENCE):
    """Describe the evaluated ranking only. No cutoff is selected for deployment.

    Tied scores enter together. An unattainable precision goal has zero TP and
    recall. Among equally precise improving points, report the one with most TP.
    """
    reference = _counts(reference)
    y, scores = np.asarray(y), np.asarray(scores)
    if y.ndim != 1 or not y.size or scores.shape != y.shape:
        raise ValueError("Expected nonempty, matching one-dimensional labels and scores")
    if y.dtype.kind not in "biuf" or not np.all((y == 0) | (y == 1)):
        raise ValueError("Labels must be binary")
    if scores.dtype.kind not in "biuf" or not np.isfinite(scores).all():
        raise ValueError("Scores must be finite real numbers")
    positives = np.count_nonzero(y)
    totals = reference["tp"] + reference["fn"], reference["tn"] + reference["fp"]
    if (positives, y.size - positives) != totals:
        raise ValueError("Cannot compare predictions on different class totals")

    tn, fp, fn, tp, _ = confusion_matrix_at_thresholds(y, scores)
    better = (tp > reference["tp"]) & (tp + tn > reference["tp"] + reference["tn"])
    perfect = (tp > 0) & (fp == 0)
    high = (tp > 0) & (tp >= 99 * fp)
    perfect_tp = int(tp[perfect].max(initial=0))
    high_tp = int(tp[high].max(initial=0))

    best_precision = best_counts = None
    candidates = np.flatnonzero(better)[::-1]  # Highest recall first for precision ties.
    if candidates.size:
        precision = tp[candidates] / (tp[candidates] + fp[candidates])
        index = precision.argmax()
        best = candidates[index]
        best_counts = dict(tp=int(tp[best]), fp=int(fp[best]), tn=int(tn[best]), fn=int(fn[best]))
        best_precision = float(precision[index])
    return {
        "most_true_positives_at_zero_fp": perfect_tp,
        "max_recall_at_zero_fp": perfect_tp / positives,
        "most_true_positives_at_99_percent": high_tp,
        "max_recall_at_99_percent": high_tp / positives,
        "highest_precision_with_both_improvements": best_precision,
        "counts_at_highest_precision": best_counts,
        "any_point_meets_all_three": bool(np.any(better & perfect)),
        "any_point_meets_all_three_at_99_percent": bool(np.any(better & high)),
    }
