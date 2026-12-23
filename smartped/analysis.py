"""Score fixed whole-recording predictions with children as the uncertainty unit."""

import numpy as np
from scipy.stats import beta
from sklearn.metrics import average_precision_score, roc_auc_score

from wheeze import goal
from wheeze.metrics import confusion, decision_metrics, difference, precision_averages

SCORES = ("baseline", "primary", "format")
CALLS = ("baseline", "primary", "strict")
RATES = ("precision", "recall", "accuracy", "f1", "mean_patient_recall")
DRAWS, SEED = 2000, 42


def _is(values, kinds, shape):
    return isinstance(values, np.ndarray) and values.dtype.kind in kinds and values.shape == shape


def _validate(y, patient, fold, scores, calls):
    """Reject wrong types instead of converting them. Messages never quote the data."""
    shape = (np.size(y),)
    if not all(_is(values, "iu", shape) for values in (y, patient, fold)):
        raise ValueError("Labels, patients and folds must be integer arrays of one length")
    if not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Labels must contain both classes and only zeros and ones")
    if set(scores) != set(SCORES) or set(calls) != set(CALLS):
        raise ValueError("Unexpected set of score or decision names")
    if not all(_is(v, "f", shape) and np.isfinite(v).all() for v in scores.values()):
        raise ValueError("Each score must be a finite floating array with one value per row")
    if not all(_is(values, "b", shape) for values in calls.values()):
        raise ValueError("Each decision must be a boolean array with one value per row")
    if np.any(calls["strict"] & ~calls["primary"]):
        raise ValueError("A strict call requires a primary call")
    _, first, member = np.unique(patient, return_index=True, return_inverse=True)
    if not np.array_equal(fold[first][member], fold):
        raise ValueError("Each patient must belong to exactly one fold")
    return fold[first], member


def _table(y, positive, member):
    """Count TN, FP, FN and TP in that order. Each row is a whole patient."""
    table = np.zeros((member.max() + 1, 4), dtype=np.int64)
    np.add.at(table, (member, 2 * y.astype(np.int64) + positive), 1)
    return table


def _draws(strata):
    """Resample patients with replacement inside each fold, keeping its patient count."""
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(strata == f) for f in np.unique(strata)]
    return np.concatenate(
        [g[rng.integers(len(g), size=(DRAWS, len(g)))] for g in groups], axis=1
    )


def _ratio(top, bottom):
    return np.divide(top, bottom, out=np.full(len(top), np.nan), where=bottom > 0)


def _rates(table, draw):
    """Compute every rate in every draw. Undefined ratios are NaN, never zero or one."""
    tn, fp, fn, tp = table[draw].sum(axis=1).T
    recall = _ratio(table[:, 3], table[:, 2:].sum(axis=1))
    affected = np.isfinite(recall)
    return dict(zip(RATES, (
        _ratio(tp, tp + fp),
        _ratio(tp, tp + fn),
        _ratio(tp + tn, tn + fp + fn + tp),
        _ratio(2 * tp, 2 * tp + fp + fn),
        _ratio(np.where(affected, recall, 0)[draw].sum(axis=1), affected[draw].sum(axis=1)),
    )))


def _intervals(rates, boundary):
    """Give percentile intervals and the number of draws in which each rate exists."""
    result = {}
    for name, values in rates.items():
        values = values[np.isfinite(values)]
        hidden = not len(values) or (name == "precision" and boundary)
        limits = None if hidden else np.quantile(values, [0.025, 0.975]).tolist()
        result[name] = {
            "interval_95": limits,
            "zero_width": limits is not None and limits[0] == limits[1],
            "valid_draws": len(values),
        }
    return result


def _boundary(table):
    """Resampling cannot invent an unseen error, so precision of 0 or 1 gets no interval."""
    _, fp, _, tp = table.sum(axis=0)
    return bool(fp == 0 or tp == 0)


def _upper(events, total):
    """One-sided 95% exact binomial upper limit."""
    if not total:
        return None
    return 1.0 if events == total else float(beta.ppf(0.95, events + 1, total - events))


def _summary(y, positive, table):
    counts = confusion(y, positive)
    tn, fp, fn, tp = table.T
    affected = fn + tp > 0
    called, alarmed = int(np.sum(fp + tp > 0)), int(np.sum(fp > 0))
    return {
        "confusion": counts,
        "metrics": decision_metrics(counts),
        "precision_averages": precision_averages(counts),
        "calls": int(positive.sum()),
        "no_calls": not called,
        "sparse": called < 10,
        "patients_with_calls": called,
        "called_patients_with_negatives": int(np.sum(((fp + tp) > 0) & ((tn + fp) > 0))),
        "patients_with_detections": int(np.sum(tp > 0)),
        "patients_with_false_alarms": alarmed,
        "patients_with_wheeze_missed_entirely": int(np.sum(affected & (tp == 0))),
        "mean_patient_recall": float(np.mean(tp[affected] / (fn + tp)[affected])),
        "most_detections_on_one_patient": int(tp.max()),
        "any_false_alarm_patient_risk_upper_95": {
            "patients_with_calls": _upper(alarmed, called),
            "all_patients": _upper(alarmed, len(table)),
            "assumption": "patients are independent and identically distributed",
        },
    }


def _changes(y, positive, reference, row, base):
    """Compare both rules on the same recordings."""
    added, removed = positive & ~reference, reference & ~positive
    return {
        "new_detections": int(np.sum(added & (y == 1))),
        "lost_detections": int(np.sum(removed & (y == 1))),
        "new_false_alarms": int(np.sum(added & (y == 0))),
        "removed_false_alarms": int(np.sum(removed & (y == 0))),
        "metrics": difference(row["metrics"], base["metrics"]),
        "mean_patient_recall": row["mean_patient_recall"] - base["mean_patient_recall"],
    }


def _ranking(y, fold, scores):
    """Rank inside each fold only. A fold with one class has no ranks and no weight."""
    rows, weights = [], []
    for f in np.unique(fold):
        truth, values = y[fold == f], scores[fold == f]
        positive = int(np.sum(truth == 1))
        pairs = positive * (len(truth) - positive)
        rows.append({
            "average_precision": float(average_precision_score(truth, values)) if pairs else None,
            "roc_auc": float(roc_auc_score(truth, values)) if pairs else None,
        })
        weights.append((positive if pairs else 0, pairs))

    def pooled(name, column):
        kept = [(row[name], w[column]) for row, w in zip(rows, weights) if w[column]]
        return sum(value * w for value, w in kept) / sum(w for _, w in kept) if kept else None

    return {
        "folds": rows,
        "positive_weighted_average_precision": pooled("average_precision", 0),
        "pair_weighted_roc_auc": pooled("roc_auc", 1),
    }


def evaluate(y, patient, fold, scores, calls):
    """Return aggregate results only. Fold rows follow sorted fold order without labels."""
    strata, member = _validate(y, patient, fold, scores, calls)
    draw = _draws(strata)
    tables = {name: _table(y, calls[name], member) for name in CALLS}
    rates = {name: _rates(tables[name], draw) for name in CALLS}
    decisions = {name: _summary(y, calls[name], tables[name]) for name in CALLS}
    for name, row in decisions.items():
        row["folds_with_calls"] = len(np.unique(fold[calls[name]]))
        boundary = _boundary(tables[name])
        row["bootstrap"] = {
            "seed": SEED, "draws": DRAWS, "stratified_by_fold": True,
            "precision_suppressed_at_boundary": boundary,
            "percentile_95": _intervals(rates[name], boundary),
        }
        if name != "baseline":
            row["goal"] = goal.check(row["confusion"], reference=decisions["baseline"]["confusion"])
            row["change_from_baseline"] = _changes(
                y, calls[name], calls["baseline"], row, decisions["baseline"])
            paired = {key: rates[name][key] - rates["baseline"][key] for key in RATES}
            row["bootstrap"]["paired_change_95"] = _intervals(
                paired, boundary or _boundary(tables["baseline"]))
    primary = decisions["primary"]["goal"]
    return {
        "primary_gains_both": primary["higher_recall"] and primary["higher_accuracy"],
        "strict_nonempty_zero_fp": decisions["strict"]["goal"]["precision_100_percent"],
        "decisions": decisions,
        "ranking": {name: _ranking(y, fold, scores[name]) for name in SCORES},
    }
