"""Check the saved training and test reports without ML packages or audio."""

import argparse
import hashlib
import json
from math import isclose
from pathlib import Path


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _recount(name, counts, cohort, metrics):
    tp, fp, tn, fn = (counts[k] for k in ("tp", "fp", "tn", "fn"))
    n, positives = cohort["cycles"], cohort["positive_cycles"]
    _require(all(type(x) is int and x >= 0 for x in (tp, fp, tn, fn))
             and tp + fn == positives and tn + fp == n - positives,
             f"Class totals differ for {name}")
    precision = tp / (tp + fp) if tp + fp else None
    recall, accuracy, specificity = tp / positives, (tp + tn) / n, tn / (tn + fp)
    expected = {"precision": precision, "sensitivity": recall, "accuracy": accuracy,
                "specificity": specificity, "f1": 2 * tp / (2 * tp + fp + fn),
                "balanced_accuracy": (recall + specificity) / 2}
    for key, value in expected.items():
        actual = metrics[key]
        match = actual is value if None in (actual, value) else isclose(actual, value)
        _require(match, f"{name} {key} disagrees with the counts")
    return precision, recall, accuracy


def _verify_nested(training):
    """Include all outer groups, even when calibration found no valid cutoff."""
    stress = training["stress_test"]
    inner = stress["inner_selections"]
    folds = training["validation"]["folds"]
    _require([item["held_out_fold"] for item in inner] == [fold["fold"] for fold in folds],
             "Unexpected outer folds")
    for name in training["validation"]["cutoffs"]:
        pooled = stress["pooled_confusion"][name]
        _recount(f"nested {name}", pooled, training["train"], stress["pooled_metrics"][name])
        missing = []
        total = dict.fromkeys(("tp", "fp", "tn", "fn"), 0)
        for item, fold in zip(inner, folds):
            c = item["held_out_confusion"][name]
            _require(c["tp"] + c["fn"] == fold["positive_cycles"]
                     and sum(c.values()) == fold["cycles"]
                     and item["training_patients"] + fold["patients"] == training["train"]["patients"],
                     f"Outer cohort mismatch for {name}")
            if item["selection"][name] is None:
                missing.append(fold["fold"])
                _require(c["tp"] == c["fp"] == 0, f"Calls without a cutoff for {name}")
            for key in total:
                total[key] += c[key]
        _require(total == pooled, f"Nested counts disagree for {name}")
        _require(missing == stress["folds_without_cutoff"][name],
                 f"Missing cutoff list differs for {name}")


def verify(training, evaluation):
    """Check internal consistency. Only a training rerun can verify the fits."""
    for key in ("split", "train", "auxiliary", "validation", "provenance"):
        _require(training[key] == evaluation[key], f"Training and test reports differ on {key}")
    _require("test" not in training, "Expected the training-only report")
    _require(evaluation["patient_overlap"] == evaluation["split"]["final_shared_patients"] == 0,
             "Reports indicate overlapping patients")
    selection = training["validation"]
    fields = ("cutoffs", "previous_primary", "previous_grouped_scores", "calibration", "folds")
    payload = {k: selection[k] for k in fields}
    if "skipped_assignments" in selection:
        payload["skipped_assignments"] = selection["skipped_assignments"]
    raw = json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":"))
    _require(hashlib.sha256(raw.encode()).hexdigest() == selection["selection_sha256"],
             "Training selection fingerprint mismatch")

    _verify_nested(training)
    reference = evaluation["goal"]["reference_confusion"]
    _require(evaluation["goal"]["previous_counts_reproduced"]
             == (evaluation["previous"]["confusion"] == reference),
             "Incorrect reference comparison")
    targets = {"previous": selection["previous_primary"], **selection["cutoffs"]}
    lines = []
    for name, cut in targets.items():
        result = evaluation[name]
        if cut is None:
            _require(result is None, f"Unavailable cutoff used for {name}")
            lines.append(f"{name:15} unavailable")
            continue
        _require(result is not None and result["threshold"] == cut["threshold"],
                 f"Cutoff mismatch for {name}")
        counts = result["confusion"]
        tp, fp, tn = (counts[k] for k in ("tp", "fp", "tn"))
        precision, recall, accuracy = _recount(name, counts, evaluation["test"], result["metrics"])
        if name != "previous":
            improved = tp > reference["tp"] and tp + tn > reference["tp"] + reference["tn"]
            perfect = improved and fp == 0
            meets_99 = improved and tp >= 99 * fp
            _require(result["target_check"]["all_three"] == perfect
                     and result["target_check"]["all_three_at_99_percent"] == meets_99,
                     f"Incorrect goal check for {name}")
            if name == "strict":
                _require(perfect == evaluation["goal"]["met"], "Incorrect joint goal result")
        p = "undefined" if precision is None else f"{precision:.2%}"
        lines.append(f"{name:15} {tp:4d} {fp:4d} {p:>10} {recall:8.2%} {accuracy:9.2%}")
    if targets["strict"] is None:
        _require(not evaluation["goal"]["met"], "An unavailable strict rule cannot succeed")
    return lines


def _check_patients(name, result, cohort):
    """Check feasible patient totals. Individual recall still requires the data."""
    d, c = result["diagnostics"], result["confusion"]
    n, positive = cohort["patients"], cohort["patients_with_wheeze"]
    calls = d["patients_with_predictions"]
    found = d["patients_with_true_positives"]
    alarms = d["patients_with_false_positives"]
    missed = d["patients_with_wheeze_missed_entirely"]
    largest = d["most_false_positives_in_one_patient"]
    mean = d["mean_patient_sensitivity"]
    _require(all(type(v) is int and v >= 0 for v in (calls, found, alarms, missed, largest))
             and max(found, alarms) <= calls <= min(n, found + alarms)
             and found + missed == positive and found <= c["tp"] and missed <= c["fn"]
             and (found == 0) == (c["tp"] == 0)
             and (alarms == 0) == (c["fp"] == 0)
             and alarms <= c["fp"] <= alarms * largest
             and largest + max(0, alarms - 1) <= c["fp"]
             and type(mean) in (float, int) and 0 <= mean <= found / positive
             and (mean == 0) == (c["tp"] == 0) and (mean == 1) == (c["fn"] == 0),
             f"Inconsistent patient diagnostics for {name}")


def check_baseline(earlier, transfer):
    """Verify the optional ICBHI-only report on exactly the same cohort."""
    _require(all(earlier[k] == transfer[k] for k in ("split", "train", "test"))
             and earlier["patient_overlap"] == 0, "Different ICBHI cohorts or patient overlap")
    cohort = earlier["test"]
    _recount("ICBHI ensemble", earlier["confusion"], cohort, earlier["metrics"])
    _require(earlier["confusion"] == transfer["previous"]["confusion"],
             "The earlier ICBHI ensemble counts did not reproduce")
    row = earlier["logistic_baseline"]
    _require(row["validation"]["selected"]["threshold"] == row["threshold"],
             "Logistic cutoff differs from training")
    counts = row["confusion"]
    p, r, a = _recount("logistic", counts, cohort, row["metrics"])
    _check_patients("logistic", row, cohort)
    _check_patients("ICBHI ensemble", earlier, cohort)
    _require(earlier["diagnostics"] == transfer["previous"]["diagnostics"],
             "The earlier ICBHI patient diagnostics did not reproduce")
    precision = "undefined" if p is None else f"{p:.2%}"
    return (f'{"logistic":15} {counts["tp"]:4d} {counts["fp"]:4d} {precision:>10}'
            f' {r:8.2%} {a:9.2%}')


def main():
    parser = argparse.ArgumentParser(prog="python -m examples.verify_reports", description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=Path("reports"))
    directory = parser.parse_args().report_dir
    try:
        train, test = (json.loads((directory / name).read_text(encoding="utf-8"))
                       for name in ("transfer_stress.json", "transfer.json"))
        lines = verify(train, test)
        original = directory / "metrics.json"
        if original.is_file():
            lines.insert(0, check_baseline(json.loads(original.read_bytes()), test))
        cohort = test["test"]
        sample = (f"Test set of {cohort['cycles']:,} cycles from {cohort['patients']} patients, "
                  f"including {cohort['positive_cycles']:,} wheezing cycles.")
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as exc:
        parser.exit(1, f"Cannot reconcile reports: {exc}\n")
    print("Saved counts, nested folds, operating points and training fingerprint agree.")
    print(sample)
    print("Model              TP   FP  Precision   Recall  Accuracy")
    print(*lines, sep="\n")
    outcome = "met" if test["goal"]["met"] else "unmet"
    print(f"Strict goal {outcome} (100% precision with higher recall and accuracy).")


if __name__ == "__main__":
    main()
