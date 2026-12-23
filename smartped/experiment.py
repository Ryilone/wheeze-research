"""Run the prespecified five-fold procedure and retain only aggregate results."""

import hashlib
import json
import platform
from importlib.metadata import version

import numpy as np

from wheeze.metrics import confusion
from . import analysis, data, model, record


def _predictions_digest(scores, calls):
    """One digest over unrounded outer scores and calls in worksheet order."""
    h = hashlib.sha256()
    for group, dtype in ((scores, "<f8"), (calls, "u1")):
        for name in sorted(group):
            h.update(group[name].astype(dtype, copy=False).tobytes())
    return h.hexdigest()


def _cohort(y, patient):
    return {
        "recordings": len(y),
        "positives": int(y.sum()),
        "patients": len(np.unique(patient)),
        "patients_with_wheeze": len(np.unique(patient[y == 1])),
        "patients_with_negatives": len(np.unique(patient[y == 0])),
    }


def summarize(cohort, scores, calls, settings):
    y, patient, fold = cohort.y, cohort.patient, cohort.fold
    output = analysis.evaluate(y, patient, fold, scores, calls)
    folds = []
    for k, cut in zip(np.unique(fold), settings, strict=True):
        selected = fold == k
        folds.append({
            "fold": int(k),
            **_cohort(y[selected], patient[selected]),
            "thresholds": cut,
            "confusion": {name: confusion(y[selected], c[selected]) for name, c in calls.items()},
        })
    total = _cohort(y, patient)
    constant_ap = sum(f["positives"] ** 2 / f["recordings"] for f in folds) / total["positives"]
    return {
        **output,
        "cohort": total,
        "folds": folds,
        "training_patient_overlap": 0,  # verified by data.load and model.crossfit
        "folds_disabling_strict": sum(None in cut["strict_margins"] for cut in settings),
        "always_negative_accuracy": 1 - total["positives"] / total["recordings"],
        "constant_score_weighted_average_precision": constant_ap,
        "predictions_sha256": _predictions_digest(scores, calls),
    }


def run(data_dir, output_dir, expected):
    if record.fingerprint() != expected:
        raise ValueError("Different SMART-Ped study fingerprint")
    destination = output_dir / "smartped.json"
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("Choose a fresh output directory")
    cohort = data.load(data_dir)
    print("Fitting the ten pairs of excluded patient folds", flush=True)
    result = summarize(cohort, *model.crossfit(cohort.x, cohort.y, cohort.patient, cohort.fold))
    result.update({
        "plan": record.manifest(),
        "plan_sha256": expected,
        "runtime": {
            "python": platform.python_version(),
            "threads_requested": 1,
            **{name: version(name) for name in ("numpy", "scipy", "scikit-learn")},
        },
    })
    if record.sha256(record.canonical(result["plan"])) != expected:
        raise ValueError("Study sources changed while running")
    encoded = json.dumps(result, sort_keys=True, allow_nan=False, indent=2) + "\n"
    output_dir.mkdir(exist_ok=True, parents=True)
    with destination.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(encoded)
    print(f"Wrote {destination}")
