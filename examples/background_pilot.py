"""Probe the periodicity classifier with real and matched artificial backgrounds.

Use only the original ICBHI training partition. No test predictions are made.
"""

import argparse
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from sklearn.metrics import average_precision_score

from examples.backgrounds import mix
from wheeze import data, model, periodicity
from wheeze.fetch import ARCHIVE, SPLIT
from wheeze.metrics import confusion, decision_metrics

SEED = 20261223
NAMES = ("clean", "real", "placebo")


def inputs(signals):
    return np.stack([periodicity.features(x) for x in signals])


def calibrate(x, y, patients):
    """Fit inner models and choose one F1 cutoff plus one zero-false-call cutoff."""
    folds = model.patient_folds(y, patients)
    scores = np.full(len(y), np.nan)
    for key in range(5):
        valid = folds == key
        fitted = periodicity.fit(x[~valid], y[~valid])
        scores[valid] = fitted.scores(x[valid])
    if not np.isfinite(scores).all():
        raise ValueError("Missing inner-fold score")
    primary, _ = model.f1_threshold(y, scores)
    strict = np.nextafter(scores[y == 0].max(), np.inf)
    return primary, strict if (scores[y == 1] >= strict).any() else np.inf


def predict(cycles):
    """Score three versions of each outer fold using one fit and one pair of cutoffs."""
    y, people = cycles.y, cycles.patients
    folds = model.patient_folds(y, people)
    features = inputs(cycles.signals)
    scores = {k: np.full(len(y), np.nan) for k in NAMES}
    cuts = np.full((5, 2), np.nan)
    details = []
    for k in range(5):
        valid = folds == k
        train, held = cycles.take(~valid), cycles.take(valid)
        if np.intersect1d(train.patients, held.patients).size:
            raise ValueError("Overlapping people in the background probe")
        cuts[k] = calibrate(features[~valid], train.y, train.patients)
        fitted = periodicity.fit(features[~valid], train.y)
        real, placebo, counts = mix(held, train, seed=SEED + k)
        scores["clean"][valid] = fitted.scores(features[valid])
        scores["real"][valid] = fitted.scores(inputs(real))
        scores["placebo"][valid] = fitted.scores(inputs(placebo))
        del real, placebo
        details.append({**counts, "patients": len(np.unique(held.patients)), "cycles": int(valid.sum()),
                        "threshold": float(cuts[k, 0]),
                        "strict": float(cuts[k, 1]) if np.isfinite(cuts[k, 1]) else None})
    if not all(np.isfinite(v).all() for v in scores.values()):
        raise ValueError("Missing outer-fold score")
    return folds, scores, cuts, details


def paired(y, patients, masks):
    """Keep the same sampled patients for both comparisons, including repeated cycles."""
    _, person = np.unique(patients, return_inverse=True)
    n = int(person.max()) + 1
    draws = np.random.default_rng(42).integers(n, size=(2000, n))

    def totals(row):
        return np.bincount(person, weights=row, minlength=n)[draws].sum(axis=1)

    def interval(values):
        return {"draws": len(values),
                "percentile_95": np.quantile(values, [0.025, 0.975]).tolist() if len(values) else None}

    valid = (totals(y == 1) > 0) & (totals(y == 0) > 0)
    real, control = masks["real"], masks["placebo"]
    delta = totals(real & (y == 0)) - totals(control & (y == 0))
    hits = masks["clean"] & (y == 1)
    keep = hits & real
    usable = valid & (totals(hits) > 0)
    return {
        "net_fp_real_minus_placebo": interval(delta[valid]),
        "real_retention": interval(totals(keep)[usable] / totals(hits)[usable]),
    }


def performance(cycles, mask, reference):
    y, people = cycles.y, cycles.patients
    c = confusion(y, mask)
    affected, n = np.unique(people[y == 1], return_counts=True)
    per_person = np.array([(mask & (y == 1) & (people == p)).sum() for p in affected])
    gained, lost = mask & ~reference, ~mask & reference
    return {
        **c, **decision_metrics(c),
        "patients_hit": int((per_person > 0).sum()),
        "patients_with_false_calls": len(np.unique(people[mask & (y == 0)])),
        "mean_patient_recall": float(np.mean(per_person / n)),
        "recordings_with_false_calls": len(np.unique(cycles.stems[mask & (y == 0)])),
        "added_tp": int((gained & (y == 1)).sum()), "lost_tp": int((lost & (y == 1)).sum()),
        "added_fp": int((gained & (y == 0)).sum()), "lost_fp": int((lost & (y == 0)).sum()),
    }


def summarize(cycles, folds, scores, cuts, details):
    report = {"training": cycles.describe(), "seed": SEED, "folds": details}
    # Compare scores only within a common fit. Weight fold APs by their positive counts.
    ap = {}
    for k, values in scores.items():
        total = 0
        for i in range(5):
            ix = folds == i
            y = cycles.y[ix]
            total += y.sum() * average_precision_score(y, values[ix])
        ap[k] = float(total / cycles.y.sum())
    report["within_fold_average_precision"] = ap
    for j, name in enumerate(("primary", "strict")):
        masks = {k: v >= cuts[folds, j] for k, v in scores.items()}
        rows = {k: performance(cycles, v, masks["clean"]) for k, v in masks.items()}
        rows["paired"] = paired(cycles.y, cycles.patients, masks)
        report[name] = rows
    clean, real, placebo = (report["primary"][k] for k in NAMES)
    retained = clean["tp"] - real["lost_tp"]
    evidence = real["fp"] > max(clean["fp"], placebo["fp"])
    fraction = retained / clean["tp"] if clean["tp"] else None
    report["mechanism"] = {
        "more_false_calls_than_both_controls": evidence,
        "fraction_of_clean_hits_retained": fraction,
        "supports_retraining": evidence and clean["tp"] > 0 and 10 * retained >= 9 * clean["tp"],
    }
    return report


def read_training(directory):
    for source in (ARCHIVE, SPLIT):
        source.verify(directory / source.name)
    with ZipFile(directory / ARCHIVE.name) as archive:
        split = (directory / SPLIT.name).read_text(encoding="utf-8")
        train, test = data.partition(archive, split)
        if data.split_audit(archive, split, train, test)["final_shared_patients"]:
            raise ValueError("Expected patient-disjoint partitions")
        return data.read_cycles(archive, train)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    try:
        training = read_training(args.data_dir)
        report = summarize(training, *predict(training))
    except (OSError, ValueError) as exc:
        sys.exit(f"Background check stopped. {exc}\nSee the README for the ICBHI download.")
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
