"""Compare five fixed nominations on the same training patients.

The five assignments each produce a full set of out-of-fold scores. They are
sensitivity checks on base fitting, never five independent samples.
"""

from fractions import Fraction

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from wheeze import assessment, context
from wheeze.metrics import confusion
from . import rules

DETECTION = ("crossdomain", "peers")
PRECISION = ("robust", "ridge", "coincidence")
# Original nominations, before refactoring into this package. Only tie-breakers.
LEDGER = {
    "crossdomain": (2, "ed15cf6841b4db4cc1c0fc8bb2a5c8e0e8ee02f41ac52af95e0306077348db90"),
    "peers": (3, "da82814a978056c90a4f5e913f476b449053546370fce1fc912235d0237391b3"),
    "robust": (1, "25e747d4377746ccc5eeed5b210d53aedf62cccc502fde62484c60fc4b613302"),
    "ridge": (2, "4df5279f489df6d5114f5a7c3122b71895ab71c1cf3129ccf608caaf6ac143c5"),
    "coincidence": (3, "966c86b8afeed08cd6e67fde7932e184b72135fb6e776f38ffaedc62a18c1f89"),
}


def nominations(row, cuts):
    """Return decisions and the continuous rankings defined before the screen."""
    timed = row.scores.primary
    scores = {
        "transfer": row.scores.transfer, "timed": timed,
        "crossdomain": rules.rescue_score(row, cuts, rules.NOMINATED["crossdomain"]),
        "peers": timed + 0.1 * np.clip(row.scores.event - timed, -2.0, 2.0),
        "robust": row.conservative,
    }
    strict = rules.above(row.scores.transfer, cuts["transfer_strict"])
    high = rules.above(row.scores.transfer, cuts["transfer_high"])
    masks = {
        "transfer": rules.above(row.scores.transfer, cuts["transfer_primary"]),
        "timed": rules.above(timed, cuts["primary"]),
        "transfer_strict": strict,
        "crossdomain": scores["crossdomain"] >= 0,
        "peers": scores["peers"] >= -1.59,
        "robust": rules.strict(row, "robust", rules.NOMINATED["robust"]),
        "ridge": rules.strict(row, "ridge", rules.NOMINATED["ridge"]),
        "coincidence": strict | (high & (row.recurrence >= 0.05)),
    }
    return masks, scores


def by_person(rows, patients):
    _, membership = np.unique(patients, return_inverse=True)
    return np.stack([np.bincount(membership, row) for row in np.atleast_2d(rows)])


def paired_intervals(candidates, comparator, y, patients, repeats=10_000, seed=20261221):
    """Resample whole patients within strata. Average assignments before resampling.

    Use the largest standardized error among the submitted detectors for the
    one-sided accuracy bound. This does not adjust for unsubmitted experiments.
    """
    positives = by_person(y, patients)[0]
    sizes = by_person(np.ones(len(y)), patients)[0]
    pos = positives > 0
    change = np.stack([by_person((c == y).astype(int) - (comparator == y), patients).mean(0)
                       for c in candidates])
    rng = np.random.default_rng(seed)
    weights = np.zeros((repeats, len(sizes)))
    for group in (pos, ~pos):
        n = group.sum()
        if n:
            weights[:, group] = rng.multinomial(n, np.full(n, 1 / n), repeats)
    point = 1000 * change.sum(axis=1) / sizes.sum()
    sample = 1000 * (weights @ change.T) / (weights @ sizes)[:, None]
    se = sample.std(axis=0, ddof=1)
    errors = (sample - point) / np.where(se > 0, se, 1)
    adjustment = np.quantile(np.where(se > 0, errors, 0).max(axis=1), 0.95)
    draws = np.random.default_rng(seed).integers(pos.sum(), size=(repeats, pos.sum()))
    results = []
    for i, candidate in enumerate(candidates):
        hits = by_person((candidate & y).astype(int) - (comparator & y), patients)
        recall = hits.mean(axis=0)[pos] / positives[pos]
        results.append({
            "correct_gain_per_1000": float(point[i]),
            "adjusted_lower_95": float(point[i] - adjustment * se[i]),
            "patients_with_net_change": int(np.count_nonzero(change[i])),
            "patient_recall_change": float(recall.mean()),
            "patient_recall_interval_95": np.quantile(recall[draws].mean(axis=1), [0.025, 0.975]).tolist(),
        })
    return results


def _blocks(folds, y):
    """Score order is comparable only inside a single calibration."""
    if folds is None:
        return [slice(None)]
    if folds.shape != y.shape:
        raise ValueError("Expected one outer fold per cycle")
    return [folds == key for key in np.unique(folds)]


def detection_checks(calls, ref, scores, y, patients, *, folds=None):
    """Distinguish a changed ranking from a changed number of calls."""
    gains = by_person((calls & y).astype(int) - (ref & y), patients)
    correct = by_person((calls == y).astype(int) - (ref == y), patients)
    positives = by_person(y, patients)[0]
    has = positives > 0
    delta = (gains[:, has] / positives[has]).mean(axis=1)
    # Favour transfer in a tied score block, giving it an optimistic comparison.
    matched = []
    blocks = _blocks(folds, y)
    for row, score in zip(calls, scores, strict=True):
        reference_hits = 0
        for block in blocks:
            order = np.lexsort((~y[block], -score[block]))
            reference_hits += y[block][order[:row[block].sum()]].sum()
        matched.append(int(y[row].sum() - reference_hits))
    tp, ok = gains.sum(axis=1), correct.sum(axis=1)
    drop_tp = tp - np.maximum(gains.max(axis=1), 0)
    drop_ok = ok - np.maximum(correct.max(axis=1), 0)
    result = {
        "tp_gain": tp.astype(int).tolist(),
        "correct_gain": ok.astype(int).tolist(),
        "patient_recall_change": delta.tolist(),
        "matched_call_tp_gain": matched,
        "tp_gain_without_best_patient": drop_tp.astype(int).tolist(),
        "correct_gain_without_best_patient": drop_ok.astype(int).tolist(),
        "stricter_check": bool(drop_tp.min() > 0 and drop_ok.min() > 0
                               and delta.min() >= -1e-12 and min(matched) > 0),
    }
    if folds is None:
        result["eligible"] = bool(tp.sum() > 0 and ok.sum() > 0
                                  and delta.mean() >= 0 and sum(matched) > 0)
    return result


def precision_checks(calls, strict, transfer, timed, y, patients, *, folds=None):
    hits = by_person(calls & y, patients)
    people = (hits > 0).sum(axis=1)
    tp = hits.sum(axis=1)
    fp = (calls & ~y).sum(axis=1)
    baseline = by_person(strict & y, patients)
    # One reversal is a weak test. Also show results without the acoustic guard.
    blocks = _blocks(folds, y)

    def differs(scores):
        for block in blocks:
            for z, c in zip(scores[:, block], calls[:, block], strict=True):
                if c.any() and not c.all() and z[c].min() <= z[~c].max():
                    return True
        return False

    changed = {k: differs(v) for k, v in (("timed", timed), ("transfer", transfer))}
    ceiling = np.zeros(len(calls), dtype=int)
    for block in blocks:
        scores, labels = transfer[:, block], y[block]
        highest_negative = scores[:, ~labels].max(axis=1, keepdims=True, initial=-np.inf)
        ceiling += (scores[:, labels] > highest_negative).sum(axis=1)
    result = {
        "minimum_patients": int(people.min()), "minimum_tp": int(tp.min()),
        "tp_over_transfer_ceiling": (tp - ceiling).astype(int).tolist(),
        "differs_from_single_cutoff": changed,
        "stricter_check": bool(not fp.any() and people.min() >= 10
                               and (2 * hits.max(axis=1) <= tp).all()
                               and (tp > baseline.sum(axis=1)).all()
                               and (people >= (baseline > 0).sum(axis=1)).all()),
    }
    if folds is None:
        result["eligible"] = bool(not fp.any() and people.min() >= 2 and all(changed.values()))
    return result


def pick_detection(rows):
    def rank(name):
        r = rows[name]
        return (-min(*r["tp_gain"], *r["correct_gain"]), -min(r["patient_recall_change"]),
                *LEDGER[name])
    return min((k for k, v in rows.items() if v["eligible"]), key=rank, default=None)


def pick_precision(rows, stress):
    """Rank survivors by the worst false-positive rate, then coverage and complexity."""
    def rank(name):
        rates = []
        for condition in ("degraded", "combined", "hf"):
            c = stress[condition][name]
            rates.append(Fraction(c["fp"], c["tn"] + c["fp"]))
        return (max(rates), -rows[name]["minimum_patients"], -rows[name]["minimum_tp"],
                *LEDGER[name])
    return min((k for k, v in rows.items() if v["eligible"]), key=rank, default=None)


def stats(mask, y, patients, paired, score=None):
    totals = assessment.summarize(y.astype(int), mask, patients)
    hits, possible = rules.patient_hits(mask, y, patients)
    result = {
        **totals["confusion"],
        "accuracy": totals["metrics"]["accuracy"], "precision": totals["metrics"]["precision"],
        "recall": totals["metrics"]["sensitivity"],
        "patients_hit": totals["patients_with_detections"],
        "patients_called": totals["patients_with_calls"],
        "patients_with_false_calls": totals["patients_with_false_alarms"],
        "largest_patient_share": float(hits.max() / hits.sum()) if hits.sum() else None,
        "mean_patient_recall": float((hits / possible).mean()),
        "by_alignment": {key: confusion(y[ix], mask[ix])
                         for key, ix in (("aligned", paired), ("unpaired", ~paired))},
    }
    if score is not None:
        result["average_precision"] = float(average_precision_score(y, score))
        result["auroc"] = float(roc_auc_score(y, score))
    return result


def screen(views, cuts, cycles):
    y, patients = cycles.y == 1, cycles.patients
    _, breaths = context.grouping(cycles.stems, cycles.bounds)
    paired = context._aggregate(cycles.y, breaths, len) > 1
    rows, results, fingerprints = {}, {}, {}
    for scheme, view in views.items():
        masks, scores = nominations(view, cuts)
        fingerprints[scheme] = assessment.prediction_digest(view.scores.primary, masks)
        for k, mask in masks.items():
            rows.setdefault(k, []).append(mask)
            results.setdefault(k, {})[scheme] = stats(mask, y, patients, paired, scores.get(k))
    calls = {k: np.stack(v) for k, v in rows.items()}
    transfer = np.stack([v.scores.transfer for v in views.values()])
    timed = np.stack([v.scores.primary for v in views.values()])
    detection = {k: detection_checks(calls[k], calls["transfer"], transfer, y, patients)
                 for k in DETECTION}
    intervals = paired_intervals([calls[k] for k in DETECTION], calls["transfer"], y, patients)
    for k, interval in zip(DETECTION, intervals, strict=True):
        detection[k]["intervals"] = interval
    precision = {k: precision_checks(calls[k], calls["transfer_strict"], transfer, timed, y, patients)
                 for k in PRECISION}
    return {
        "assignments": list(views), "metrics": results, "decision_sha256": fingerprints,
        "detection": detection, "precision": precision, "detection_finalist": pick_detection(detection),
    }
