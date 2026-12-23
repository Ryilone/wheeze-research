"""Verify the follow-up aggregates and training commitment using only Python."""

import argparse
from fractions import Fraction
import json
from math import ceil, isclose, isfinite
from pathlib import Path
import re

from examples.verify_confirmation import (
    _assessment, _available, _goal, _intervals, _ints, _line, _risk_limit, _row,
)
from examples.verify_reports import _require
from followup import record
from wheeze import protocol

CELLS = ("tn", "fp", "fn", "tp")
ASSIGNMENTS = ["grouped", "device", "shuffled_42", "shuffled_617", "tone"]
RULES = {"transfer", "timed", "detection", "transfer_strict", "timed_strict", "precision",
         "timed_control", "transfer_control"}
PROBES = {"gain_0.5", "gain_2", "pink_20db", "trim_50ms", "isolated",
          *(f"tone_{hz}hz_{db}db" for hz in (150, 250, 400) for db in (10, 20))}


def _counts(row, n=4025, positives=786):
    c = {key: row[key] for key in CELLS}
    _require(_ints(*c.values()) and sum(c.values()) == n and c["tp"] + c["fn"] == positives,
             "Inconsistent class counts")
    return c


def _coverage(row, c, people=77, affected=38):
    tp, fp = c["tp"], c["fp"]
    called, hit, false = (row[k] for k in ("patients_called", "patients_hit",
                                          "patients_with_false_calls"))
    _require(_ints(called, hit, false) and max(hit, false) <= called <= min(people, hit + false)
             and (tp > 0) == (hit > 0) and (fp > 0) == (false > 0) and false <= fp
             and hit <= min(tp, affected), "Incorrect patient coverage")
    if "most_detections_on_one_patient" in row:
        peak = row["most_detections_on_one_patient"]
        _require(_ints(peak) and peak <= tp and peak + hit - 1 <= tp <= hit * peak,
                 "Impossible concentration of hits")


def _number(value):
    return type(value) in (int, float) and isfinite(value)


def _settings(settings, family):
    """Reject settings outside the predeclared grids, including invalid sentinels."""
    _require(set(settings) == {"base", "detection", "precision_family", "precision",
                              "timed_control", "transfer_control"}
             and family in {"ridge", "robust"} and settings["precision_family"] == family,
             "Unexpected calibration fields")
    rule = settings["detection"]
    if rule is not None:
        distance, threshold = rule["allowance"], rule["support"]
        _require(set(rule) == {"allowance", "support"} and _number(distance)
                 and distance in (0, 0.25, 0.5, 1)
                 and (threshold == "always" or (threshold == "never" and distance == 0)
                      or (_number(threshold) and 2 * threshold in range(-8, 7))),
                 "Invalid agreement setting")
    for key in ("precision", "timed_control", "transfer_control"):
        rule = settings[key]
        if rule is None:
            continue
        if family == "robust":
            _require(set(rule) == {"threshold"} and _number(rule["threshold"])
                     and round(rule["threshold"], 2) == rule["threshold"], "Invalid margin cutoff")
        else:
            purity = rule["purity"]
            valid = (_number(purity) and purity in (0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85)
                     if key == "precision" else purity is None)
            _require(set(rule) == {"primary", "purity"} and valid and _number(rule["primary"])
                     and 4 * rule["primary"] in range(-4, 37), "Invalid gliding tone cutoff")


def _alignment_support(row):
    """Pairing depends on interval boundaries, never on the classifier or split."""
    a = row["by_alignment"]["aligned"]
    return a["tp"] + a["fn"], a["tn"] + a["fp"]


def _metrics(row, aligned):
    c = _counts(row)
    tp, fp = c["tp"], c["fp"]
    precision = tp / (tp + fp) if tp + fp else None
    _require(all(_number(row[k]) for k in ("recall", "accuracy", "mean_patient_recall"))
             and (row["precision"] is None or _number(row["precision"]))
             and row["precision"] == precision and row["recall"] == tp / 786
             and row["accuracy"] == (tp + c["tn"]) / 4025, "Incorrect decision metrics")
    _coverage(row, c)
    hit = row["patients_hit"]
    _require(0 <= row["mean_patient_recall"] <= hit / 38 + 1e-12
             and (row["mean_patient_recall"] == 0) == (tp == 0), "Incorrect mean recall")
    share = row["largest_patient_share"]
    if tp:
        peak = round(share * tp)
        _require(share == peak / tp and peak + hit - 1 <= tp <= hit * peak,
                 "Impossible concentration of hits")
    else:
        _require(share is None, "Concentration without detections")
    a, b = (row["by_alignment"][k] for k in ("aligned", "unpaired"))
    _require(set(row["by_alignment"]) == {"aligned", "unpaired"}
             and set(a) == set(b) == set(CELLS) and _ints(*a.values(), *b.values())
             and all(a[k] + b[k] == c[k] for k in CELLS) and _alignment_support(row) == aligned,
             "Incompatible microphone counts")


def _detection(rows, references, checks, intervals, *, pooled=False):
    keys = ("tp_gain", "correct_gain", "patient_recall_change", "matched_call_tp_gain",
            "tp_gain_without_best_patient", "correct_gain_without_best_patient")
    n = len(rows)
    _require(all(len(checks[k]) == n for k in keys), "Unexpected detection comparisons")
    for i, (a, b) in enumerate(zip(rows, references, strict=True)):
        dt = a["tp"] - b["tp"]
        correct = dt + b["fp"] - a["fp"]
        change = a["mean_patient_recall"] - b["mean_patient_recall"]
        _require(checks["tp_gain"][i] == dt and checks["correct_gain"][i] == correct
                 and isclose(checks["patient_recall_change"][i], change, abs_tol=1e-12),
                 "Mismatched detection gain")
        # The largest positive contribution is at least the rounded-up mean.
        # Only the 38 patients with wheezes can contribute new detections.
        for key, gain, people in (("tp", dt, 38), ("correct", correct, 77)):
            remaining = checks[f"{key}_gain_without_best_patient"][i]
            _require(type(remaining) is int and remaining <= gain - max(0, ceil(gain / people)),
                     "Impossible gain after removing the most helpful patient")
    passed = (min(checks["tp_gain_without_best_patient"]) > 0
              and min(checks["correct_gain_without_best_patient"]) > 0
              and min(checks["patient_recall_change"]) >= -1e-12
              and min(checks["matched_call_tp_gain"]) > 0)
    _require(passed is checks["stricter_check"], "Incorrect stricter detection check")
    lower = intervals["one_sided_lower_95" if pooled else "adjusted_lower_95"]
    a, b = intervals["patient_recall_interval_95"]
    _require(isfinite(lower) and -1 <= a <= b <= 1
             and isclose(intervals["correct_gain_per_1000"],
                         sum(checks["correct_gain"]) * 1000 / (n * 4025), abs_tol=1e-12)
             and isclose(intervals["patient_recall_change"],
                         sum(checks["patient_recall_change"]) / n, abs_tol=1e-12),
             "Incorrect paired estimates")


def _precision(rows, references, checks):
    diff = checks["differs_from_single_cutoff"]
    _require(set(diff) == {"timed", "transfer"} and all(type(x) is bool for x in diff.values()),
             "Missing precision controls")
    hits = min(r["tp"] for r in rows)
    people = min(r["patients_hit"] for r in rows)
    passed = (not any(r["fp"] for r in rows) and people >= 10
              and all(a["largest_patient_share"] <= 0.5 and a["tp"] > b["tp"]
                      and a["patients_hit"] >= b["patients_hit"]
                      for a, b in zip(rows, references, strict=True)))
    _require(passed is checks["stricter_check"] and checks["minimum_patients"] == people
             and checks["minimum_tp"] == hits, "Incorrect stricter precision check")
    return people >= 2 and hits > 0 and not any(r["fp"] for r in rows) and all(diff.values())


def _screen(screen, training, aligned):
    original = training["validation"]
    _require(screen["assignments"] == ASSIGNMENTS
             and screen["base_selection_sha256"] == original["selection_sha256"]
             and screen["settings"]["base"] == original["cutoffs"],
             "Changed assignments or original cutoffs")
    models = screen["metrics"]
    _require(set(models) == {"transfer", "timed", "transfer_strict", "robust", "ridge",
                             "coincidence", "crossdomain", "peers"}, "Missing nomination")
    stamps = screen["decision_sha256"]
    _require(set(stamps) == set(ASSIGNMENTS) and len(set(stamps.values())) == len(ASSIGNMENTS)
             and all(re.fullmatch("[0-9a-f]{64}", value) for value in stamps.values()),
             "Incomplete or repeated screen fingerprint")
    for name, rows in models.items():
        _require(set(rows) == set(ASSIGNMENTS), "Wrong assignment set")
        for group in ASSIGNMENTS:
            _metrics(rows[group], aligned)
            if name in {"timed", "transfer", "robust", "crossdomain", "peers"}:
                _require(all(_number(rows[group][k]) and 0 <= rows[group][k] <= 1
                             for k in ("average_precision", "auroc")), "Invalid ranking statistic")
    for group in ASSIGNMENTS:
        old = original["icbhi"][group]
        _require(_counts(models["transfer"][group]) == old["transfer_primary"]["confusion"]
                 and _counts(models["timed"][group]) == old["decisions"]["primary"]["confusion"],
                 "Training comparison disagrees with the earlier models")
    _require(set(screen["detection"]) == {"crossdomain", "peers"}
             and set(screen["precision"]) == {"robust", "ridge", "coincidence"},
             "Unexpected selection field")
    def ordered(name):
        return [models[name][k] for k in ASSIGNMENTS]

    ranks = {}
    for name, r in screen["detection"].items():
        _detection(ordered(name), ordered("transfer"), r, r["intervals"])
        valid = (sum(r["tp_gain"]) > 0 and sum(r["correct_gain"]) > 0
                 and sum(r["patient_recall_change"]) >= 0 and sum(r["matched_call_tp_gain"]) > 0)
        _require(valid is r["eligible"], "Incorrect detection eligibility")
        if valid:
            ranks[name] = (-min(*r["tp_gain"], *r["correct_gain"]),
                           -min(r["patient_recall_change"]), 2 if name == "crossdomain" else 3)
    _require(min(ranks, key=ranks.get) == screen["detection_finalist"] == "crossdomain",
             "Changed detection finalist")
    ranks = {}
    for name, r in screen["precision"].items():
        valid = _precision(ordered(name), ordered("transfer_strict"), r)
        _require(valid is r["eligible"], "Incorrect precision eligibility")
        if valid:
            rates = []
            for condition, n, pos in (("combined", 4025, 786), ("degraded", 4025, 786),
                                      ("hf", 2373, 694)):
                cells = _counts(screen["stress"][condition][name], n, pos)
                rates.append(Fraction(cells["fp"], n - pos))
            ranks[name] = (max(rates), -r["minimum_patients"], -r["minimum_tp"],
                           1 if name == "robust" else 2)
    _require(set(screen["stress"]) == {"combined", "degraded", "hf"}
             and all(set(methods) == set(ranks) for methods in screen["stress"].values()),
             "Unexpected stress scoring")
    best = min(ranks, key=ranks.get)
    settings = screen["settings"]
    _require(set(ranks) == {"ridge", "robust"} and best == screen["precision_finalist"]
             == settings["precision_family"], "Changed precision finalist")
    _settings(settings, best)
    expected = {"primary": 3.5, "purity": 0.7} if best == "ridge" else {"threshold": 5.43}
    _require(settings["precision"] == expected
             and settings["detection"] == {"allowance": 1.0, "support": -1.0},
             "Training decisions differ from the nominations")


def _bootstrap(row, reference):
    boot = row["bootstrap"]
    boundary = row["tp"] == 0 or row["fp"] == 0
    draws, usable, defined, paired = (boot[k] for k in (
        "draws", "draws_with_both_classes", "draws_with_precision", "draws_with_both_precisions"))
    base = reference["bootstrap"]
    _require(_ints(draws, usable, defined, paired) and draws == 2000 and boot["seed"] == 42
             and 0 < usable == base["draws_with_both_classes"] <= draws and defined <= usable
             and (row["tp"] + row["fp"] > 0 or defined == 0)
             and max(0, defined + base["draws_with_precision"] - usable)
             <= paired <= min(defined, base["draws_with_precision"])
             and boot["precision_interval_suppressed_at_boundary"] is boundary,
             "Invalid nested bootstrap support")
    _intervals("nested", boot["percentile_95"], paired=False, suppress_precision=boundary or not defined)
    suppress = boundary or base["precision_interval_suppressed_at_boundary"] or not paired
    _intervals("paired", boot["paired_change_95"], paired=True, suppress_precision=suppress)


def _nested_calls(fold):
    """A stricter rule cannot gain calls or reach new people on the same rows."""
    counts, coverage, settings = (fold[k] for k in ("outcomes", "coverage", "settings"))

    def subset(small, large):
        extra_tp = counts[large]["tp"] - counts[small]["tp"]
        extra_fp = counts[large]["fp"] - counts[small]["fp"]
        for key, limit in (("patients_hit", extra_tp), ("patients_with_false_calls", extra_fp),
                           ("patients_called", extra_tp + extra_fp),
                           ("most_detections_on_one_patient", extra_tp)):
            _require(0 <= coverage[large][key] - coverage[small][key] <= limit,
                     f"Inconsistent nested calls for {small} and {large}")

    agreement = settings["detection"]
    if agreement is None:
        subset("transfer", "detection")  # Equal counts previously checked.
    else:
        subset("timed", "detection")
        if agreement["support"] == "never":
            subset("detection", "timed")
        if agreement["support"] == "always":
            subset("transfer", "detection")
    subset("timed_strict", "timed")
    subset("timed_strict", "transfer_strict")

    # Within each of these groups the score is identical. Only the cutoff varies.
    cuts = settings["base"]
    for name, thresholds in (("timed", {"timed": cuts["primary"]}),
                             ("transfer", {"transfer": cuts["transfer_primary"],
                                           "transfer_strict": cuts["transfer_strict"]})):
        control = settings[name + "_control"]
        if control is not None:
            key = "threshold" if settings["precision_family"] == "robust" else "primary"
            thresholds[name + "_control"] = control[key]
        for a, u in thresholds.items():
            for b, v in thresholds.items():
                if a != b and u is not None and v is not None and u >= v:
                    subset(a, b)


def _partition(part, family, aligned):
    metrics, folds = part["metrics"], part["folds"]
    _require(set(metrics) == RULES and set(part["with_full_training_settings"]) == RULES,
             "Missing control or finalist")
    for fold in folds:
        settings, results = fold["settings"], fold["outcomes"]
        _require(set(results) == set(fold["coverage"]) == RULES and settings["precision_family"] == family,
                 "Wrong rule in a training fold")
        for name, c in results.items():
            _counts(c, fold["cycles"], fold["positives"])
            _coverage(fold["coverage"][name], c, fold["patients"], fold["patients_with_wheeze"])
        _settings(settings, family)
        cuts = settings["base"]
        available = _available("icbhi", {"cutoffs": cuts})
        _require((settings["detection"] is not None) == available["primary"],
                 "Unexpected detection fallback")
        if settings["detection"] is None:
            _require(results["detection"] == results["transfer"], "Invalid transfer fallback")
        enabled = {"transfer": cuts["transfer_primary"] is not None, "timed": available["primary"],
                   "timed_strict": available["strict"], "transfer_strict": cuts["transfer_strict"] is not None,
                   **{k: settings[k] is not None for k in ("precision", "transfer_control", "timed_control")}}
        for k, ready in enabled.items():
            if not ready:
                _require(results[k]["tp"] == results[k]["fp"] == 0, "Called without cutoff")
        _nested_calls(fold)
    for name, row in metrics.items():
        _metrics(row, aligned)
        _counts(part["with_full_training_settings"][name])
        for key in CELLS:
            _require(sum(f["outcomes"][name][key] for f in folds) == row[key],
                     "Fold totals do not match pooled metrics")
        by_fold = [f["coverage"][name] for f in folds]
        for key in ("patients_called", "patients_hit", "patients_with_false_calls"):
            _require(sum(f[key] for f in by_fold) == row[key], "Fold patient counts do not add up")
        peak = max(f["most_detections_on_one_patient"] for f in by_fold)
        _require(row["largest_patient_share"] == (peak / row["tp"] if row["tp"] else None),
                 "Incorrect largest patient share")
        limits = row["patient_risk_upper_95"]
        fp = row["patients_with_false_calls"]
        _require(_risk_limit(fp, 77, limits["all_patients"])
                 and _risk_limit(fp, row["patients_called"], limits["patients_with_calls"]),
                 "Incorrect patient-level false-call bounds")
        _bootstrap(row, metrics["transfer"])
    _detection([metrics["detection"]], [metrics["transfer"]], part["detection_checks"],
               part["detection_intervals"], pooled=True)
    _precision([metrics["precision"]], [metrics["transfer_strict"]], part["precision_checks"])
    probes = part["sensitivity"]
    _require(set(probes) == (PROBES if part["seed"] == record.SEEDS[0] else set()),
             "Unexpected sensitivity analyses")
    for name, calls in probes.items():
        _require(set(calls) == RULES, "Incomplete sensitivity comparison")
        for method, c in calls.items():
            if name.startswith("tone_"):
                old = metrics[method]["fp"]
                _require(_ints(c["fp"], c["added_fp"], c["removed_fp"])
                         and c["removed_fp"] <= old and c["added_fp"] <= 3239 - old
                         and c["fp"] == old + c["added_fp"] - c["removed_fp"],
                         "Impossible tone-probe counts")
            else:
                _counts(c)


def verify_files(directory, references, *, training_only=False):
    raw = (directory / "challenge_training.json").read_bytes()
    document = json.loads(raw)
    expected, saved = record.sources(), document["sources_sha256"]
    changed = [k for k in sorted(expected.keys() | saved.keys()) if expected.get(k) != saved.get(k)]
    _require(not changed, "Changed study sources " + ", ".join(changed))
    training = json.loads((references / "confirmation_stress.json").read_bytes())
    keys = set(protocol.SHARED) - {"provenance", "validation"}
    _require(document["provenance"] == training["provenance"]
             and document["training"] == {k: training[k] for k in keys}
             and document["training"]["split"]["final_shared_patients"] == 0,
             "Training input or split mismatch")
    aligned = _alignment_support(document["screen"]["metrics"]["transfer"]["grouped"])
    _screen(document["screen"], training, aligned)
    eligible = record.eligible(document)
    for part in document["nested"]["partitions"]:
        _partition(part, document["screen"]["precision_finalist"], aligned)
    path = directory / "challenge.json"
    if not any(eligible.values()):
        _require(not path.exists(), "No method qualified for test scoring")
    if training_only or not any(eligible.values()):
        return eligible
    result = json.loads(path.read_bytes())
    reference = json.loads((references / "confirmation.json").read_bytes())
    original = reference["icbhi"]
    _require(_ints(result["patient_overlap"])
             and reference["validation"]["selection_sha256"] == training["validation"]["selection_sha256"]
             and result["training_sha256"] == protocol.sha256(raw)
             and result["base_predictions_sha256"] == original["predictions_sha256"]
             and result["test"] == original["test"] and result["patient_overlap"] == 0
             and result["transfer"] == original["previous"]["confusion"],
             "The retrospective comparison changed its inputs or predictions")
    _require(result["decisions"].keys() == {k for k, v in eligible.items() if v}
             and re.fullmatch("[0-9a-f]{64}", result["predictions_sha256"]),
             "Missing or unauthorized decision")
    for name, row in result["decisions"].items():
        _row(name, row, result["test"])
        _assessment(name, row, result["test"], "icbhi", original["previous"])
        for key, ref in (("goal_vs_transfer", result["transfer"]),
                         ("goal_vs_frozen_transfer", original["frozen_transfer_reference"])):
            _require(row[key] == _goal(row["confusion"], ref), "Invalid precision goal claim")
    return eligible


def _show_training(document, approved):
    family = document["screen"]["precision_finalist"]
    print(f"Training check on 77 people. The precision candidate is {family}.")
    print("Partition  Rule                 TP   FP  People hit")
    for part in document["nested"]["partitions"]:
        for name in ("transfer", "detection", "precision", "timed_control", "transfer_control"):
            r = part["metrics"][name]
            print(f'{part["seed"]:8}   {name:18} {r["tp"]:4} {r["fp"]:4} {r["patients_hit"]:11}')
    print("Training eligibility", ", ".join(f"{k}={'yes' if ok else 'no'}" for k, ok in approved.items()))


def _show_test(result):
    print("\nRetrospective ICBHI test on 49 people. People counts those with a true detection.")
    print("Rule           TP   FP   FN    TN  Precision   Recall  Accuracy  People")
    for name, row in result["decisions"].items():
        print(_line(name, row))
    for name, row in result["decisions"].items():
        goal = row["goal_vs_transfer"]
        precision = "met" if goal["precision_100_percent"] else "unmet"
        joint = "met" if goal["all_three"] else "unmet"
        print(f"{name} — 100% observed precision {precision}, "
              f"joint goal with higher accuracy and recall than transfer {joint}.")


def main():
    parser = argparse.ArgumentParser(prog="python -m examples.verify_challenge", description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=Path("reports"))
    parser.add_argument("--reference-dir", type=Path, default=Path("reports"),
                        help="Directory with the matching timed experiment reports")
    parser.add_argument("--training-only", action="store_true", help="Check training eligibility only")
    args = parser.parse_args()
    try:
        approved = verify_files(args.report_dir, args.reference_dir, training_only=args.training_only)
        document = json.loads((args.report_dir / "challenge_training.json").read_bytes())
        print("Checked aggregate counts, selection and patient risk bounds. Predictions were not rerun.")
        _show_training(document, approved)
        if args.training_only or not any(approved.values()):
            print("No test evaluation verified.")
        else:
            _show_test(json.loads((args.report_dir / "challenge.json").read_bytes()))
    except (KeyError, TypeError, IndexError, ValueError, OSError, AttributeError, ArithmeticError) as exc:
        parser.exit(1, f"Challenge verification failed. {exc}\n")


if __name__ == "__main__":
    main()
