"""Run the grouped wheeze experiment and compare against the original logistic model."""

import hashlib
from zipfile import ZipFile

import numpy as np

from . import detector, model
from .data import partition, read_cycles, split_audit
from .features import matrix
from .metrics import (
    bootstrap, confusion, device_summary, diagnostics, difference, metrics, precision_averages,
    ranking_limits, target_check,
)
from .operating import OPERATING_POINTS
from .validation import stress_test, validate


def _score_summary(scores):
    """Compare reproducibility and score scale without publishing per-cycle data."""
    values = np.ascontiguousarray(scores, dtype="<f8")
    if not np.isfinite(values).all():
        raise ValueError("Expected finite scores for every cycle")
    return {
        "sha256_float64_le": hashlib.sha256(values.tobytes()).hexdigest(),
        "percentiles": {str(q): float(np.percentile(values, q)) for q in (5, 50, 95, 99)},
    }


def _evaluate(test, scores, threshold, repeats, reference=None):
    counts = confusion(test.y, scores >= threshold)
    return {
        "threshold": threshold,
        "metrics": metrics(test.y, scores, threshold),
        "confusion": counts,
        "precision_averages": precision_averages(counts),
        "diagnostics": diagnostics(
            test.y, scores, test.patients, test.devices, test.crackles, threshold
        ),
        "bootstrap": bootstrap(
            test.y, scores, test.patients, threshold, repeats=repeats, reference=reference
        ),
    }


def run(archive: ZipFile, split_text, *, validation_only=False, stress=False,
        repeats=2000, device="cpu", original_counts=None):
    """Fit and select on training patients before opening any test recordings."""
    train_stems, test_stems = partition(archive, split_text)
    print(f"Reading {len(train_stems)} training recordings ...", flush=True)
    train = read_cycles(archive, train_stems)
    print("Reproducing the grouped logistic baseline ...", flush=True)
    baseline_x, names = matrix(train.signals)
    columns, selection = model.select(baseline_x, train.y, train.patients, names)
    selected = selection["selected"]
    print(f"Extracting periodicity features and spectrograms for {device} ...", flush=True)
    inputs = detector.transform(train.signals)
    validation, folds, oof = validate(inputs, train, device)
    cutoffs = validation["cutoffs"]
    print(f"Training out-of-fold average precision {validation['average_precision']:.4f}",
          flush=True)
    report = {
        "split": split_audit(archive, split_text, train_stems, test_stems),
        "train": {
            **train.describe(),
            "by_device": device_summary(train.y, train.patients, train.devices),
        },
        "validation": validation,
        "logistic_baseline": {"validation": selection},
    }
    if stress:
        report["stress_test"] = stress_test(inputs, train, folds, oof, device)
    if validation_only or stress:
        return report, None

    print("Refitting the fixed models on all training patients ...", flush=True)
    baseline = model.fit(baseline_x[:, columns], train.y, selected["penalty"])
    fitted = detector.fit(inputs, train.y, device)
    del inputs
    print(f"Evaluating {len(test_stems)} held-out recordings ...", flush=True)
    test = read_cycles(archive, test_stems)
    overlap = np.intersect1d(train.patients, test.patients)
    if overlap.size:
        raise ValueError("Overlapping train and test patients")

    # Each model produces one score for every cycle. Test labels stay out of
    # feature extraction, model fitting, context aggregation and cutoff choice.
    test_x, test_names = matrix(test.signals)
    if names != test_names:
        raise ValueError("Inconsistent logistic feature names")
    reference = baseline.predict_proba(test_x[:, columns])[:, 1]
    parts = fitted.components(detector.transform(test.signals))
    local, scores = detector.combine(parts, test.stems, test.bounds)

    report["patient_overlap"] = int(overlap.size)
    report["test"] = test.describe()
    report["score_summary"] = {
        "training_out_of_fold": _score_summary(oof),
        "test": _score_summary(scores),
        "test_cycle_only": _score_summary(local),
        "test_logistic": _score_summary(reference),
    }
    report["constant_baseline"] = metrics(test.y, np.full(len(test.y), train.y.mean()), 0.5)
    old = report["logistic_baseline"]
    old.update(_evaluate(test, reference, selected["threshold"], repeats))
    # Keep the original benchmark fixed if a different machine reproduces
    # slightly different logistic scores.
    benchmark = old["confusion"] if original_counts is None else original_counts
    local_cutoff = validation["cycle_only_cutoff"]["threshold"]
    ablation = _evaluate(test, local, local_cutoff, repeats,
                         (scores, cutoffs["primary"]["threshold"]))
    report["cycle_only_ablation"] = ablation
    for name in OPERATING_POINTS:
        if cutoffs[name] is None:
            report[name] = None
            continue
        paired = (reference, selected["threshold"])
        result = _evaluate(test, scores, cutoffs[name]["threshold"], repeats, paired)
        result["change_from_logistic"] = difference(result["metrics"], old["metrics"])
        result["target_check"] = target_check(result["confusion"], benchmark)
        if name == "primary":
            report.update(result)
        else:
            report[name] = result
    ablation["change_from_primary"] = difference(ablation["metrics"], report["metrics"])
    report["goal"] = {
        "deciding_cutoff": "strict",
        "reference_confusion": benchmark,
        "logistic_counts_reproduced": old["confusion"] == benchmark,
        "met": report["strict"] is not None and report["strict"]["target_check"]["all_three"],
    }
    report["descriptive_ranking_limits"] = ranking_limits(test.y, scores, benchmark)
    return report, (test.y, scores, reference)
