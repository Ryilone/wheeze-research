"""Choose binary decision cutoffs using training patients' out-of-fold scores."""

import numpy as np
from sklearn.metrics import confusion_matrix_at_thresholds

OPERATING_POINTS = ("primary", "strict", "conservative")


def _fold_floors(y, scores, folds, cutoffs):
    """Minimum recall and accuracy across folds at every candidate score."""
    recall = np.ones(len(cutoffs))
    accuracy = np.ones(len(cutoffs))
    for fold in np.unique(folds):
        mask = folds == fold
        pos = np.sort(scores[mask & (y == 1)])
        neg = np.sort(scores[mask & (y == 0)])
        if not len(pos) or not len(neg):
            raise ValueError("Each validation fold needs both classes")
        # With a >= rule, a score tied with the threshold is predicted positive.
        tp = len(pos) - np.searchsorted(pos, cutoffs)
        tn = np.searchsorted(neg, cutoffs)
        recall = np.minimum(recall, tp / len(pos))
        accuracy = np.minimum(accuracy, (tp + tn) / mask.sum())
    return recall, accuracy


def choose_cutoffs(y, scores, folds):
    """Return a recall-protected cutoff and a separate 99% precision attempt.

    Use the same numerical cutoff for every patient and device. A threshold
    predicting no positives cannot meet the precision target.
    """
    y, scores, folds = map(np.asarray, (y, scores, folds))
    if y.ndim != 1 or scores.shape != y.shape or folds.shape != y.shape:
        raise ValueError("Expected equally sized vectors of labels, scores and folds")
    if not np.array_equal(np.unique(y), [0, 1]) or not np.isfinite(scores).all():
        raise ValueError("Expected both binary classes and finite scores")
    if np.unique(folds).size < 2:
        raise ValueError("Expected at least two validation folds")

    tn, fp, fn, tp, thresholds = confusion_matrix_at_thresholds(y, scores)
    min_recall, min_accuracy = _fold_floors(y, scores, folds, thresholds)
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    # Compare counts before rounding. For example 283/286 falls short of 99%.
    target = 100 * tp >= 99 * (tp + fp)
    eligible = (min_recall >= 0.50) & (min_accuracy >= 0.75)

    def point(i):
        return {
            "threshold": float(thresholds[i]),
            "precision": float(precision[i]),
            "sensitivity": float(recall[i]),
            "accuracy": float((tp[i] + tn[i]) / len(y)),
            "tp": int(tp[i]),
            "fp": int(fp[i]),
            "minimum_fold_sensitivity": float(min_recall[i]),
            "minimum_fold_accuracy": float(min_accuracy[i]),
        }

    def best_recall(mask):
        # Thresholds are descending. Prefer the fewest false positives in a tie.
        return int(np.argmax(np.where(mask, recall, -1)))

    if (eligible & target).any():
        primary = best_recall(eligible & target)
        rule = "maximum_recall_at_99_percent_with_floors"
    elif eligible.any():
        primary = best_recall(eligible & (precision == precision[eligible].max()))
        rule = "maximum_precision_with_floors"
    else:
        # This also makes a very weak model's failure to meet the floors explicit.
        primary = int(np.argmax(2 * tp / (2 * tp + fp + fn)))
        rule = "fallback_maximum_f1"
    return {
        "primary": point(primary),
        "rule": rule,
        "strict": point(best_recall(target)) if target.any() else None,
    }


def strict_across_splits(y, score_rows, *, conservative=False, negative_upper=None):
    """Maximize worst-case recall subject to training-only false alarm limits.

    Each row covers the same labeled cycles in the same order. Never concatenate
    the rows to inflate the sample size. A stricter threshold can occasionally
    *lower* precision, so search the exact union of scores, including ties.
    The conservative comparison requires zero errors in at least 100 positive
    predictions per assignment instead of targeting 99% empirical precision.
    Optional upper bounds guard the false-positive constraint against missing
    recordings. True positives and the cutoff grid always use complete scores.
    """
    y = np.asarray(y)
    rows = np.asarray(score_rows, dtype=float)
    if (y.ndim != 1 or rows.ndim != 2 or rows.shape[1] != len(y)
            or not len(rows) or not np.isfinite(rows).all()
            or not np.array_equal(np.unique(y), [0, 1])):
        raise ValueError("Expected aligned finite score rows for both binary classes")
    upper = rows if negative_upper is None else np.asarray(negative_upper, dtype=float)
    if (upper.shape != rows.shape or not np.isfinite(upper).all()
            or np.any(upper < rows)):
        raise ValueError("Expected finite upper bounds covering all complete scores")
    thresholds = np.unique(rows)[::-1]
    positives = int(y.sum())
    worst_tp = np.full(len(thresholds), positives)
    eligible = np.ones(len(thresholds), dtype=bool)
    for scores, limit in zip(rows, upper):
        pos = np.sort(scores[y == 1])
        neg = np.sort(limit[y == 0])
        tp = len(pos) - np.searchsorted(pos, thresholds)
        fp = len(neg) - np.searchsorted(neg, thresholds)
        if conservative:
            eligible &= (tp >= 100) & (fp == 0)
        else:
            eligible &= (tp > 0) & (100 * tp >= 99 * (tp + fp))
        worst_tp = np.minimum(worst_tp, tp)
    if not eligible.any():
        return None
    # Among ties choose the highest cutoff so no extra false positives are added.
    i = np.argmax(np.where(eligible, worst_tp, -1))
    return {
        "threshold": float(thresholds[i]),
        "minimum_sensitivity_across_splits": float(worst_tp[i] / positives),
    }
