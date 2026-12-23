"""Training-only evaluation with grouped thresholds and optional nested validation."""

import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold

from . import detector, joint
from .data import RATE
from .metrics import confusion, decision_metrics, metrics
from .model import duration_control, patient_folds
from .operating import OPERATING_POINTS, choose_cutoffs, strict_across_splits


def _train_rows(patients, valid):
    """Drop every row of any held-out patient, including rows on other recorders."""
    return ~np.isin(patients, patients[valid])


def cross_fit(inputs, cycles, groups, device, *, supplement=None):
    """Produce one prediction per cycle from fits that exclude its patient."""
    scores = {name: np.full(len(groups), np.nan) for name in ["periodicity", *detector.VIEWS]}
    if supplement is not None:
        scores["joint"] = np.full(len(groups), np.nan)
    for group in np.unique(groups):
        valid = groups == group
        train = _train_rows(cycles.patients, valid)
        if not train.any() or not valid.any():
            raise ValueError("Empty training or validation partition")
        if not np.array_equal(np.unique(cycles.y[train]), [0, 1]):
            raise ValueError(f"Group {group} leaves a training partition without both classes")
        print(f"  Validating group {group} on {valid.sum()} cycles ...", flush=True)
        if supplement is None:
            model = detector.fit(inputs.take(train), cycles.y[train], device)
        else:
            model = joint.fit(inputs.take(train), cycles.y[train], supplement, device)
        parts = model.components(inputs.take(valid))
        for name in scores:
            scores[name][valid] = parts[name]
    return scores


def _alternative_splits(cycles, n_folds):
    # In the ICBHI training partition every device can be held out. A different
    # dataset might lack both classes on the remaining equipment.
    devices = cycles.devices
    if all(np.unique(cycles.y[_train_rows(cycles.patients, devices == d)]).size == 2
           for d in np.unique(devices)):
        yield "device", devices
    for seed in (42, 617):
        split = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        groups = np.zeros(len(cycles.y), dtype=int)
        for k, (_, valid) in enumerate(split.split(groups, cycles.y, cycles.patients)):
            groups[valid] = k
        yield f"shuffled_{seed}", groups


def _points(y, scores, cutoffs):
    return {
        name: {
            "metrics": metrics(y, scores, cutoffs[name]["threshold"]),
            "confusion": confusion(y, scores >= cutoffs[name]["threshold"]),
        }
        for name in OPERATING_POINTS if cutoffs[name] is not None
    }


def validate(inputs, cycles, device):
    """Select the primary and high-precision cutoffs from training patients alone."""
    y = cycles.y
    n_folds = min(5, len(np.unique(cycles.patients)))
    folds = patient_folds(y, cycles.patients, n_folds)
    print("Grouped patient validation ...", flush=True)
    parts = cross_fit(inputs, cycles, folds, device)
    local, scores = detector.combine(parts, cycles.stems, cycles.bounds)
    cutoffs = choose_cutoffs(y, scores, folds)
    rows = {"grouped": scores}
    for name, groups in _alternative_splits(cycles, n_folds):
        print(f"Checking threshold transfer on {name} ...", flush=True)
        components = cross_fit(inputs, cycles, groups, device)
        _, rows[name] = detector.combine(components, cycles.stems, cycles.bounds)

    # High precision on a single assignment proved fragile. Require the same
    # cutoff to work on every complete set of training predictions.
    single_split = cutoffs["strict"]
    cutoffs["strict"] = strict_across_splits(y, list(rows.values()))
    cutoffs["conservative"] = strict_across_splits(y, list(rows.values()), conservative=True)
    result = {
        "cutoffs": cutoffs,
        "single_split_99_for_comparison_only": single_split,
        "cycle_only_cutoff": choose_cutoffs(y, local, folds)["primary"],
        "average_precision": float(average_precision_score(y, scores)),
        "duration_only_average_precision": duration_control(
            [len(x) / RATE for x in cycles.signals], y, folds
        ),
        "cycle_only_average_precision": {
            name: float(average_precision_score(y, z))
            for name, z in {**parts, "blend": local}.items()
        },
        "calibration": {name: _points(y, z, cutoffs) for name, z in rows.items()},
        "folds": [],
    }
    for group in np.unique(folds):
        valid = folds == group
        result["folds"].append({
            "fold": int(group),
            "patients": len(np.unique(cycles.patients[valid])),
            "cycles": int(valid.sum()),
            "positive_cycles": int(y[valid].sum()),
            "average_precision": float(average_precision_score(y[valid], scores[valid])),
            **{
                name: (confusion(y[valid], scores[valid] >= cutoffs[name]["threshold"])
                       if cutoffs[name] is not None else None)
                for name in OPERATING_POINTS
            },
        })
    return result, folds, scores


def stress_test(inputs, cycles, folds, scores, device):
    """Repeat the *entire* cutoff procedure without each outer patient group.

    The original out-of-fold scores were already produced without that group.
    The inner reruns ensure that it cannot influence its own thresholds either.
    This checks threshold selection, not the earlier search for model designs.
    """
    def inner_fit(train):
        return validate(inputs.take(train), cycles.take(train), device)[0]

    return nested_decisions(cycles, folds, scores, OPERATING_POINTS, inner_fit)


def nested_decisions(cycles, folds, scores, points, inner_fit):
    """Evaluate outer scores at cutoffs fitted without the same patients."""
    decisions = {name: np.zeros(len(scores), dtype=bool) for name in points}
    selections = []
    for group in np.unique(folds):
        valid = folds == group
        if np.intersect1d(cycles.patients[valid], cycles.patients[~valid]).size:
            raise ValueError("Outer folds must be patient-disjoint")
        print(f"Nested validation excluding group {group} ...", flush=True)
        inner = inner_fit(~valid)
        cuts = inner["cutoffs"]
        for name, pred in decisions.items():
            # If a cutoff is unavailable, count every cycle of that fold as negative.
            if cuts[name] is not None:
                pred[valid] = scores[valid] >= cuts[name]["threshold"]
        selections.append({
            "held_out_fold": int(group),
            "training_patients": len(np.unique(cycles.patients[~valid])),
            "selection": cuts,
            "calibration_splits": list(inner["calibration"]),
            "held_out_confusion": {
                name: confusion(cycles.y[valid], pred[valid]) for name, pred in decisions.items()
            },
        })
        if inner.get("skipped_assignments"):
            selections[-1]["skipped_assignments"] = inner["skipped_assignments"]
    pooled = {name: confusion(cycles.y, pred) for name, pred in decisions.items()}
    return {
        "inner_selections": selections,
        "pooled_confusion": pooled,
        "pooled_metrics": {name: decision_metrics(counts) for name, counts in pooled.items()},
    }
