"""Cycle-level performance and uncertainty estimates clustered by patient."""

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix_at_thresholds, roc_auc_score

from .context import _aggregate, grouping


def confusion(y, positive):
    """Counts by true class and prediction. The positive class is wheeze present."""
    return {
        "tn": int(np.sum((y == 0) & ~positive)),
        "fp": int(np.sum((y == 0) & positive)),
        "fn": int(np.sum((y == 1) & ~positive)),
        "tp": int(np.sum((y == 1) & positive)),
    }


def decision_metrics(counts):
    """Summarize binary calls, including pooled decisions made at different cutoffs."""
    tn, fp, fn, tp = (counts[name] for name in ("tn", "fp", "fn", "tp"))
    if tp + fn == 0 or tn + fp == 0:
        raise ValueError("Decision metrics require both binary classes")
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    return {
        "precision": tp / (tp + fp) if tp + fp else None,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1": 2 * tp / (2 * tp + fp + fn),
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "accuracy": (tp + tn) / (tn + fp + fn + tp),
    }


def precision_averages(counts):
    """Disambiguate 'overall precision' without using averages for the wheeze target."""
    tn, fp, fn, tp = (counts[name] for name in ("tn", "fp", "fn", "tp"))
    n = tn + fp + fn + tp
    positive = tp / (tp + fp) if tp + fp else None
    negative = tn / (tn + fn) if tn + fn else None
    defined = positive is not None and negative is not None
    return {
        "wheeze": positive,
        "no_wheeze": negative,
        "micro": (tn + tp) / n,
        "macro": (positive + negative) / 2 if defined else None,
        "weighted_by_support": (
            ((tp + fn) * positive + (tn + fp) * negative) / n if defined else None
        ),
    }


def metrics(y, scores, threshold):
    if not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Ranking metrics require both binary classes")
    return {
        "average_precision": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        **decision_metrics(confusion(y, scores >= threshold)),
    }


def _intervals(samples):
    """Skip undefined precision values, never counting them as perfect scores."""
    intervals = {}
    for name in samples[0]:
        values = [m[name] for m in samples if m[name] is not None]
        intervals[name] = np.quantile(values, [0.025, 0.975]).tolist() if values else None
    return intervals


def difference(current, reference):
    """Absolute change in each metric, with undefined differences left absent."""
    return {
        key: value - reference[key] if value is not None and reference[key] is not None else None
        for key, value in current.items()
    }


def bootstrap(y, scores, patients, threshold, *, repeats=2000, seed=42, reference=None):
    """Resample patients with replacement. Compare both models on identical draws."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(patients == p) for p in np.unique(patients)]
    samples, changes = [], []
    for _ in range(repeats):
        draw = rng.integers(len(groups), size=len(groups))
        idx = np.concatenate([groups[i] for i in draw])
        if y[idx].min() != y[idx].max():
            samples.append(metrics(y[idx], scores[idx], threshold))
            if reference is not None:
                old_scores, old_threshold = reference
                old = metrics(y[idx], old_scores[idx], old_threshold)
                changes.append(difference(samples[-1], old))
    if not samples:
        raise ValueError("No bootstrap sample contained both classes")
    result = {
        "seed": seed,
        "draws": repeats,
        "draws_with_both_classes": len(samples),
        "draws_with_precision": sum(m["precision"] is not None for m in samples),
        "percentile_95": _intervals(samples),
    }
    if changes:
        result["paired_change_95"] = _intervals(changes)
        result["draws_with_both_precisions"] = sum(m["precision"] is not None for m in changes)
    return result


def target_check(counts, reference):
    """Check all three goals simultaneously on the same set of cycles."""
    def totals(row):
        return row["tp"] + row["fn"], row["fp"] + row["tn"]

    if totals(counts) != totals(reference):
        raise ValueError("Cannot compare predictions on different class totals")
    tp, fp = counts["tp"], counts["fp"]
    precision = tp > 0 and 100 * tp >= 99 * (tp + fp)
    recall = tp > reference["tp"]
    accuracy = tp + counts["tn"] > reference["tp"] + reference["tn"]
    return {
        "precision_at_least_99_percent": precision,
        "higher_recall": recall,
        "higher_accuracy": accuracy,
        "all_three": precision and recall and accuracy,
    }


def ranking_limits(y, scores, reference):
    """Describe the empirical PR curve without returning or deploying a new cutoff.

    These bounds use evaluation labels. They are descriptive limits for this
    ranking only, not estimates of a threshold's performance on future patients.
    """
    tn, fp, _, tp, _ = confusion_matrix_at_thresholds(y, scores)
    better = (tp > reference["tp"]) & (tp + tn > reference["tp"] + reference["tn"])
    high = (tp > 0) & (100 * tp >= 99 * (tp + fp))
    return {
        "any_point_meets_all_three": bool(np.any(better & high)),
        "highest_precision_with_both_improvements": (
            float(np.max(tp[better] / (tp[better] + fp[better]))) if better.any() else None
        ),
        "most_true_positives_at_99_percent": int(tp[high].max(initial=0)),
    }


def device_summary(y, patients, devices, positive=None):
    """A patient can contribute to more than one device category."""
    return subgroup_summary(y, patients, devices, positive)


def subgroup_summary(y, patients, groups, positive=None):
    """Count each cycle once. A single-class group still has a confusion matrix."""
    result = {}
    for group in np.unique(groups):
        mask = groups == group
        result[str(group)] = {
            "patients": len(np.unique(patients[mask])),
            "cycles": int(mask.sum()),
            "positive_cycles": int(y[mask].sum()),
        }
        if positive is not None:
            result[str(group)]["confusion"] = confusion(y[mask], positive[mask])
    return result


def microphone_summary(cycles, scores, cuts):
    """Audit site disagreement after scoring. Each cycle belongs to one row.

    An aligned group represents one set of simultaneous microphone recordings
    with matching expert boundaries. Its sites can carry different labels.
    The labels here only describe finished predictions.
    """
    _, keys = grouping(cycles.stems, cycles.bounds)
    y = np.asarray(cycles.y, dtype=np.int64)
    size = _aggregate(y, keys, len)
    marked = _aggregate(y, keys, np.sum)
    mixed = (marked > 0) & (marked < size)
    groups = {
        "unpaired": size == 1,
        "aligned_uniform": (size > 1) & ~mixed,
        "aligned_mixed": mixed,
    }
    return {
        name: {
            "groups": len({keys[i] for i in np.flatnonzero(mask)}),
            "patients": len(np.unique(cycles.patients[mask])),
            "cycles": int(mask.sum()),
            "positive_cycles": int(y[mask].sum()),
            "confusion": {
                point: confusion(y[mask], scores[mask] >= cut["threshold"]) if cut else None
                for point, cut in cuts.items()
            },
        } for name, mask in groups.items()
    }


def diagnostics(y, scores, patients, devices, crackles, threshold):
    """Descriptive checks only. No subgroup gets its own threshold."""
    positive = scores >= threshold
    _, detected = np.unique(patients[positive & (y == 1)], return_counts=True)
    within_auc, recalls, accuracies, false_alarms = [], [], [], []
    for patient in np.unique(patients):
        mask = patients == patient
        accuracies.append(np.mean(positive[mask] == y[mask]))
        false_alarms.append(np.sum(positive[mask] & (y[mask] == 0)))
        if (y[mask] == 1).any():
            recalls.append(np.mean(positive[mask & (y == 1)]))
        if np.unique(y[mask]).size == 2:
            within_auc.append(roc_auc_score(y[mask], scores[mask]))
    by_label = {}
    for wheeze, crackle, name in (
        (0, 0, "neither"), (0, 1, "crackles_only"),
        (1, 0, "wheezes_only"), (1, 1, "both"),
    ):
        mask = (y == wheeze) & (crackles == crackle)
        by_label[name] = {"cycles": int(mask.sum()), "predicted_positive": int(positive[mask].sum())}
    return {
        "by_device": device_summary(y, patients, devices, positive),
        "by_annotation": by_label,
        "patients_with_predictions": len(np.unique(patients[positive])),
        "patients_with_true_positives": len(detected),
        "true_positives_from_five_largest_contributors": int(np.sort(detected)[-5:].sum()),
        "patients_with_false_positives": len(np.unique(patients[positive & (y == 0)])),
        "patients_with_wheeze_missed_entirely": int(np.sum(np.asarray(recalls) == 0)),
        "most_false_positives_in_one_patient": int(max(false_alarms, default=0)),
        "mean_patient_sensitivity": float(np.mean(recalls)) if recalls else None,
        "mean_patient_accuracy": float(np.mean(accuracies)) if accuracies else None,
        "patients_with_both_classes": len(within_auc),
        "mean_within_patient_roc_auc": float(np.mean(within_auc)) if within_auc else None,
    }
