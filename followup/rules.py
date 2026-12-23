"""Calibrate the nominated families using only their fitting patients."""

from itertools import product

import numpy as np

from wheeze import confirmation

# These five nominations were designed on the 77 development patients.
# Only these exact settings are compared in the initial screen.
NOMINATED = {
    "crossdomain": {"allowance": 1.0, "support": -1.0},
    "ridge": {"primary": 3.5, "purity": 0.7},
    "robust": {"threshold": 5.43},
}
ALLOWANCES = (0.0, 0.25, 0.5, 1.0)
RESCUE_GRID = (
    *product(ALLOWANCES, np.arange(-4.0, 3.1, 0.5).tolist()),
    *((m, "always") for m in ALLOWANCES),
    (0.0, "never"),
)
TIMED_GRID = np.arange(-1, 9.01, 0.25).tolist()
RIDGE_GRID = (0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85)


def above(scores, threshold):
    """An unavailable cutoff makes no positive calls. Every cycle is retained."""
    if threshold is None:
        return np.zeros_like(scores, dtype=bool)
    if not np.isfinite(threshold):
        raise ValueError("Expected a finite cutoff")
    return scores >= threshold


def rescue_score(row, cuts, rule):
    """Preserve a timed call or recover a near miss corroborated in the same cells."""
    if rule is None or cuts["primary"] is None or cuts["transfer_primary"] is None:
        raise ValueError("A continuous rescue margin needs both base cutoffs")
    primary = row.scores.primary - cuts["primary"]
    reference = row.scores.transfer - cuts["transfer_primary"] + rule["allowance"]
    support = rule["support"]
    if support == "never":
        return primary
    if support != "always":
        reference = np.minimum(reference, row.same_time - support)
    return np.maximum(primary, reference)


def patient_hits(calls, y, patients):
    """Count true detections per person in each row of [assignment, cycle]."""
    ix = y == 1
    _, membership, totals = np.unique(patients[ix], return_inverse=True, return_counts=True)
    if not len(totals):
        raise ValueError("Need patients with positive cycles to measure recall")
    detections = [np.bincount(membership, row[ix], minlength=len(totals))
                  for row in np.atleast_2d(calls)]
    return np.stack(detections), totals


def choose_rescue(rows, cuts, y, patients):
    """Repeat the full 65-setting search within the current training patients."""
    if cuts["primary"] is None or cuts["transfer_primary"] is None:
        return None
    baseline = np.stack([v.scores.transfer >= cuts["transfer_primary"] for v in rows])
    prev, totals = patient_hits(baseline, y, patients)
    correct = (baseline == y).sum(axis=1)
    best, selected = None, None
    for allowance, support in RESCUE_GRID:
        rule = {"allowance": allowance, "support": support}
        calls = np.stack([rescue_score(v, cuts, rule) >= 0 for v in rows])
        hit, _ = patient_hits(calls, y, patients)
        gain = hit - prev
        recall = (gain / totals).mean(axis=1)
        delta = (calls == y).sum(axis=1) - correct
        more = bool((gain.sum(axis=1) > 0).all() and (delta > 0).all())
        key = (more, more and bool((recall >= 0).all()),
               float(np.mean(delta / len(y) + 0.1 * recall)))
        if best is None or key > best:
            best, selected = key, rule
    return selected


def _zero_fp(calls, y):
    """Number of true calls in the weakest assignment. Empty or impure rules fail."""
    return 0 if calls[:, y == 0].any() else int(calls[:, y == 1].sum(axis=1).min())


def choose_robust(scores, y):
    """Use differences between refits on the same rows solely for calibration."""
    if scores.ndim != 2 or scores.shape[0] < 2 or not np.isfinite(scores).all():
        raise ValueError("Need at least two complete assignments")
    high = scores[:, scores.mean(axis=0) >= 2]
    if high.shape[1] < 5:
        margin = 9.0
    else:
        left, right = np.triu_indices(len(scores), 1)
        margin = np.quantile(np.abs(high[left] - high[right]), 0.95)
    threshold = round(float(scores[:, y == 0].max() + 1e-9 + margin), 2)
    return {"threshold": threshold} if _zero_fp(scores >= threshold, y) else None


def choose_ridge(scores, y, ridge=None):
    """Maximize minimum detections in a finite grid with no false calls."""
    largest, selected = 0, None
    for threshold in TIMED_GRID:
        above_cut = scores >= threshold
        for purity in RIDGE_GRID if ridge is not None else (None,):
            calls = above_cut if purity is None else above_cut & (ridge >= purity)
            hits = _zero_fp(calls, y)
            if hits > largest:
                largest, selected = hits, {"primary": threshold, "purity": purity}
    return selected


def fit(rows, cuts, y, patients, precision):
    """Fit both finalists and two calibration-only controls for the strict family."""
    if len(rows) != 5 or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Expected five training assignments with positive and negative cycles")
    timed = np.stack([r.scores.primary for r in rows])
    transfer = np.stack([r.scores.transfer for r in rows])
    if precision == "ridge":
        if rows[0].ridge is None:
            raise ValueError("Missing chirp-ridge measurements")
        chosen = choose_ridge(timed, y, rows[0].ridge)
        calibrate = choose_ridge
    elif precision == "robust":
        chosen = choose_robust(np.stack([r.conservative for r in rows]), y)
        calibrate = choose_robust
    else:
        raise ValueError("Unknown precision finalist")
    return {
        "base": cuts,
        "detection": choose_rescue(rows, cuts, y, patients),
        "precision_family": precision,
        "precision": chosen,
        "timed_control": calibrate(timed, y),
        "transfer_control": calibrate(transfer, y),
    }


def strict(row, family, rule, *, control=None):
    """Apply only the selected family. Controls omit the new acoustic evidence."""
    if rule is None:
        return np.zeros_like(row.scores.primary, dtype=bool)
    if family == "robust":
        values = row.conservative if control is None else control
        return above(values, rule["threshold"])
    if family != "ridge":
        raise ValueError("Unknown precision family")
    if control is not None:
        return above(control, rule["primary"])
    if row.ridge is None:
        raise ValueError("Missing chirp-ridge measurements")
    return above(row.scores.primary, rule["primary"]) & (row.ridge >= rule["purity"])


def decide(row, choices):
    """One decision per cycle for each rule. Never combine metrics across rules."""
    base, family = choices["base"], choices["precision_family"]
    comparator = above(row.scores.transfer, base["transfer_primary"])
    previous = confirmation.decisions(row.scores, base)
    detection = (comparator.copy() if choices["detection"] is None
                 else rescue_score(row, base, choices["detection"]) >= 0)
    return {
        "transfer": comparator,
        "timed": previous["primary"],
        "detection": detection,
        "transfer_strict": above(row.scores.transfer, base["transfer_strict"]),
        "timed_strict": previous["strict"],
        "precision": strict(row, family, choices["precision"]),
        "timed_control": strict(row, family, choices["timed_control"], control=row.scores.primary),
        "transfer_control": strict(row, family, choices["transfer_control"], control=row.scores.transfer),
    }
