"""Refit the two finalists on new partitions of the same development patients."""

import numpy as np
import torch

from wheeze import assessment, context
from wheeze.metrics import confusion
from . import acoustics, probes, rules, selection, training
from .record import PROBES, RULES, SEEDS, outcome


def assignments(y, patients, seed):
    """Shuffle whole patients within wheeze strata and deal continuously into five folds."""
    if (patients.shape != y.shape or y.ndim != 1
            or not np.array_equal(np.unique(y), [0, 1])):
        raise ValueError("Need aligned patient IDs and both classes")
    ids = np.unique(patients)
    has_wheeze = np.isin(ids, patients[y == 1])
    if min(has_wheeze.sum(), (~has_wheeze).sum()) < 5:
        raise ValueError("Need at least five people in both strata")
    rng = np.random.default_rng(seed)
    order = np.r_[rng.permutation(ids[has_wheeze]), rng.permutation(ids[~has_wheeze])]
    index = {key: i % 5 for i, key in enumerate(order)}
    return np.array([index[key] for key in patients])


def _record(store, fold, decisions):
    if decisions.keys() != RULES:
        raise ValueError("Incomplete rule set for a held-out fold")
    size = fold.sum()
    if any(m.dtype != bool or m.shape != (size,) for m in decisions.values()):
        raise ValueError("Expected exactly one binary decision per held-out cycle")
    for name, mask in decisions.items():
        store.setdefault(name, np.zeros(len(fold), dtype=bool))[fold] = mask


def _probe_results(results, clean, y):
    output = {}
    for name, calls in results.items():
        if name.startswith("tone_"):
            # Only negatives received a tone. Precision here would be misleading.
            output[name] = {
                k: {"fp": int((c & (y == 0)).sum()),
                    "added_fp": int((c & ~clean[k] & (y == 0)).sum()),
                    "removed_fp": int((~c & clean[k] & (y == 0)).sum())}
                for k, c in calls.items()
            }
        else:
            output[name] = {k: confusion(y, c) for k, c in calls.items()}
    return output


def _fold(study, device, valid, external, frozen, ridge_values, probe):
    inner = training.exclude(study, valid, external)
    x = inner.cycles
    fit = training.cross_fit(
        inner, device, ridge_values=ridge_values[~valid] if ridge_values is not None else None,
    )
    family = frozen["precision_family"]
    settings = rules.fit(list(fit.views.values()), fit.cuts, x.y, x.patients, family)
    models = [inner.refit(device)]
    del inner
    held = study.cycles.take(valid)

    def predict(signals, stems, bounds):
        return training.score(signals, stems, bounds, models, fit.correction,
                              ridge=family == "ridge")

    row = predict(held.signals, held.stems, held.bounds)
    decisions = rules.decide(row, settings)
    descriptive = rules.decide(row, frozen)
    summaries = {k: assessment.summarize(held.y, m, held.patients) for k, m in decisions.items()}
    report = {
        "patients": len(np.unique(held.patients)), "cycles": len(held.y),
        "patients_with_wheeze": len(np.unique(held.patients[held.y == 1])),
        "positives": int(held.y.sum()), "settings": settings,
        "base_selection_sha256": fit.digest,
        "outcomes": {k: s["confusion"] for k, s in summaries.items()},
        "coverage": {
            k: {"patients_called": s["patients_with_calls"],
                "patients_hit": s["patients_with_detections"],
                "patients_with_false_calls": s["patients_with_false_alarms"],
                "most_detections_on_one_patient": s["most_detections_on_one_patient"]}
            for k, s in summaries.items()
        },
    }
    changed = {}
    if probe:
        for name, signals, stems, bounds in probes.cases(held):
            print(f"  Recomputing inputs for {name} ...", flush=True)
            changed[name] = rules.decide(predict(signals, stems, bounds), settings)
    return report, decisions, descriptive, changed, row.scores


def _partition(study, device, frozen, ridge_values, seed):
    x = study.cycles
    folds = assignments(x.y, x.patients, seed)
    auxiliary = study.sprsound.folds(5)
    r, masks, fixed, altered = [], {}, {}, {}
    timed, transfer = (np.full(len(x.y), np.nan) for _ in range(2))
    for key in range(5):
        if device == "mps":
            # Successive folds use different tensor sizes on shared system memory.
            # Release unused buffers from the preceding stage, leaving live fits alone.
            torch.mps.empty_cache()
        print(f"Nested patient check {seed}, fold {key + 1}/5 ...", flush=True)
        valid = folds == key
        report, calls, descriptive, changed, scores = _fold(
            study, device, valid, auxiliary == key, frozen, ridge_values, seed == SEEDS[0],
        )
        r.append(report)
        timed[valid], transfer[valid] = scores.primary, scores.transfer
        _record(masks, valid, calls)
        _record(fixed, valid, descriptive)
        if changed.keys() != (PROBES if seed == SEEDS[0] else set()):
            raise ValueError("Incomplete probe set for a held-out fold")
        for name, probe_masks in changed.items():
            _record(altered.setdefault(name, {}), valid, probe_masks)

    if not (np.isfinite(timed).all() and np.isfinite(transfer).all()):
        raise ValueError("Missing out-of-fold scores")
    y = x.y == 1
    _, breaths = context.grouping(x.stems, x.bounds)
    paired = context._aggregate(x.y, breaths, len) > 1
    observed = {k: selection.stats(c, y, x.patients, paired) for k, c in masks.items()}
    for name, mask in masks.items():
        # Each seed reuses the same people. These are conditional intervals,
        # with a patient-level upper bound even when no call is false.
        audit = assessment.assess(x, mask, reference=masks["transfer"])
        observed[name]["patient_risk_upper_95"] = audit["any_false_alarm_per_patient_upper_95"]
        observed[name]["bootstrap"] = audit["bootstrap"]
    intervals = selection.paired_intervals(
        [masks["detection"][None]], masks["transfer"][None], y, x.patients,
    )[0]
    intervals["one_sided_lower_95"] = intervals.pop("adjusted_lower_95")
    result = {
        "seed": seed,
        "folds": r,
        "metrics": observed,
        "decision_sha256": assessment.prediction_digest(timed, masks),
        "pass": outcome(observed),
        "with_full_training_settings": {k: confusion(x.y, c) for k, c in fixed.items()},
        "detection_checks": selection.detection_checks(
            masks["detection"][None], masks["transfer"][None], transfer[None], y, x.patients,
            folds=folds,
        ),
        "precision_checks": selection.precision_checks(
            masks["precision"][None], masks["transfer_strict"][None],
            transfer[None], timed[None], y, x.patients, folds=folds,
        ),
        "detection_intervals": intervals,
        "sensitivity": _probe_results(altered, masks, x.y),
    }
    return result


def run(study, device, screen):
    """Require each objective to hold on both partitions, without combining calls."""
    frozen = screen["settings"]
    ridges = None
    if frozen["precision_family"] == "ridge":
        ridges = np.array([acoustics.ridge(s) for s in study.cycles.signals])
    partitions = [_partition(study, device, frozen, ridges, seed) for seed in SEEDS]
    return {
        "partitions": partitions,
        "eligible": {k: all(r["pass"][k] for r in partitions) for k in ("detection", "precision")},
    }
