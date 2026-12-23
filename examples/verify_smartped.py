"""Audit SMART-Ped aggregate counts and plan without recordings or ML libraries."""

import argparse
import json
import re
from math import isclose, isfinite
from pathlib import Path

from examples.verify_confirmation import _goal, _ints, _json, _risk_limit
from examples.verify_reports import _recount, _require
from smartped import record

FOLDS = ((39, 298), (43, 294), (42, 304), (40, 301), (45, 303))
RULES = {"baseline", "primary", "strict"}
TOTALS = {"recordings", "patients", "positives", "patients_with_wheeze", "patients_with_negatives"}


def _number(x):
    return type(x) in (int, float) and isfinite(x)


def _folds(report):
    folds, cohort = report["folds"], report["cohort"]
    _require(len(folds) == 5 and report["training_patient_overlap"] == 0, "Unexpected split")
    for k, (row, sizes) in enumerate(zip(folds, FOLDS), 1):
        patients, n = sizes
        p = row["positives"]
        _require(row["fold"] == k and (row["patients"], row["recordings"]) == sizes
                 and _ints(*(row[key] for key in TOTALS)) and 0 < p < n
                 and 0 < row["patients_with_wheeze"] <= min(patients, p)
                 and 0 < row["patients_with_negatives"] <= min(patients, n - p)
                 and row["patients_with_wheeze"] + row["patients_with_negatives"] >= patients,
                 "Invalid held-out cohort")
        c = row["confusion"]
        _require(c.keys() == RULES, "Missing decision rule")
        for counts in c.values():
            _require(counts.keys() == {"tp", "fp", "tn", "fn"} and _ints(*counts.values())
                     and counts["tp"] + counts["fn"] == p and sum(counts.values()) == n,
                     "Invalid fold counts")
        _require(all(c["strict"][key] <= c["primary"][key] for key in ("tp", "fp")),
                 "Strict calls exceed primary calls")
        t = row["thresholds"]
        margins = t["strict_margins"]
        inner = [f for f in folds if f["fold"] != k]
        _require(_number(t["baseline"]) and _number(t["primary"]) and len(margins) == 4
                 and all((v is None if f["patients_with_negatives"] < 4 else _number(v))
                         for v, f in zip(margins, inner)), "Invalid calibration settings")
        if None in margins:
            _require(c["strict"]["tp"] + c["strict"]["fp"] == 0, "Disabled rule made a call")
    _require(report["folds_disabling_strict"] ==
             sum(None in f["thresholds"]["strict_margins"] for f in folds), "Disabled fold mismatch")
    # For any two folds the shared fit cannot rank a negative from each
    # strictly above the other fold's largest negative.
    _require(sum(f["confusion"]["strict"]["fp"] > 0 for f in folds) <= 1,
             "Strict false calls in multiple folds contradict reciprocal calibration")
    _require(cohort == {k: sum(f[k] for f in folds) for k in TOTALS}, "Fold totals differ")
    _require(isclose(report["always_negative_accuracy"], 1 - cohort["positives"] / cohort["recordings"])
             and isclose(report["constant_score_weighted_average_precision"],
                         sum(f["positives"] ** 2 / f["recordings"] for f in folds) / cohort["positives"]),
             "Incorrect constant reference")


def _bootstrap(row, baseline):
    b = row["bootstrap"]
    c = row["confusion"]
    suppress = not c["tp"] or not c["fp"]
    _require(b["draws"] == 2000 and b["seed"] == 42 and b["stratified_by_fold"] is True
             and b["precision_suppressed_at_boundary"] is suppress, "Bootstrap settings differ")
    for kind in ("percentile_95", "paired_change_95"):
        paired = kind == "paired_change_95"
        if paired and row is baseline:
            continue
        missing = suppress or (paired and baseline["bootstrap"]["precision_suppressed_at_boundary"])
        _require(b[kind].keys() == {"precision", "recall", "accuracy", "f1", "mean_patient_recall"},
                 "Incomplete bootstrap")
        for key, item in b[kind].items():
            limits, n = item["interval_95"], item["valid_draws"]
            _require(_ints(n) and n <= 2000 and (key != "accuracy" or n == 2000), "Invalid draws")
            if key == "precision" and (row["no_calls"] or (paired and baseline["no_calls"])):
                _require(n == 0, "Precision draws without any calls")
            if n == 0 or (key == "precision" and missing):
                _require(limits is None and item["zero_width"] is False, "Unsupported interval")
            else:
                _require(len(limits) == 2 and all(map(_number, limits))
                         and (-1 if paired else 0) <= limits[0] <= limits[1] <= 1
                         and item["zero_width"] is (limits[0] == limits[1]), "Invalid interval")
                if not paired and key in ("recall", "mean_patient_recall", "f1") and not c["tp"]:
                    _require(limits == [0, 0], "Nonzero interval without a true call")
                if not paired and key in ("recall", "mean_patient_recall") and not c["fn"]:
                    _require(limits == [1, 1], "Recall must be one when no wheezes were missed")


def _coverage(row, cohort, folds, counts):
    """Use disjoint folds to bound how many distinct children can contribute."""
    for field, group, called, missed in (
        ("patients_with_detections", "patients_with_wheeze", "tp", "fn"),
        ("patients_with_false_alarms", "patients_with_negatives", "fp", "tn"),
    ):
        low = sum(max(c[called] > 0, f[group] - c[missed]) for f, c in zip(folds, counts))
        high = sum(min(c[called], f[group]) for f, c in zip(folds, counts))
        _require(low <= row[field] <= high, "Coverage conflicts with fold counts")
    people = cohort["patients_with_wheeze"]
    cap = max(f["positives"] - f["patients_with_wheeze"] + 1 for f in folds)
    tp, hit = row["confusion"]["tp"], row["patients_with_detections"]
    most, mean = row["most_detections_on_one_patient"], row["mean_patient_recall"]
    _require(_ints(most) and most <= min(cap, tp) and most + hit - 1 <= tp <= most * hit
             and _number(mean) and 0 <= mean <= 1 and tp / (cap * people) - 1e-12 <= mean
             and mean <= hit / people + 1e-12 and (mean == 0) == (tp == 0)
             and (mean == 1) == (row["confusion"]["fn"] == 0), "Invalid patient recall or peak")


def _paired(name, report, row, ref):
    """Bound additions in each fold before summing. The net change alone is insufficient."""
    change = row["change_from_baseline"]
    for cell, other, added, lost in (("tp", "fn", "new_detections", "lost_detections"),
                                     ("fp", "tn", "new_false_alarms", "removed_false_alarms")):
        counts = [f["confusion"] for f in report["folds"]]
        low = sum(max(0, c[name][cell] - c["baseline"][cell]) for c in counts)
        high = sum(min(c[name][cell], c["baseline"][other]) for c in counts)
        _require(_ints(change[added], change[lost]) and low <= change[added] <= high
                 and row["confusion"][cell] - ref["confusion"][cell] == change[added] - change[lost],
                 "Impossible paired changes")
    expected = {k: v - ref["metrics"][k] if None not in (v, ref["metrics"][k]) else None
                for k, v in row["metrics"].items()}
    _require(_json(change["metrics"]) == _json(expected)
             and change["mean_patient_recall"] == row["mean_patient_recall"] - ref["mean_patient_recall"]
             and row["goal"] == _goal(row["confusion"], ref["confusion"]),
             "Incorrect goal or paired change")


def _decision(name, report):
    row, ref = (report["decisions"][key] for key in (name, "baseline"))
    c, people = row["confusion"], report["cohort"]
    rows = [f["confusion"][name] for f in report["folds"]]
    _require(c == {key: sum(r[key] for r in rows) for key in ("tp", "fp", "tn", "fn")}
             and row["folds_with_calls"] == sum(r["tp"] + r["fp"] > 0 for r in rows),
             "Wrong pooled counts or called folds")
    cohort = dict(cycles=people["recordings"], positive_cycles=people["positives"])
    rates = _recount(name, c, cohort, row["metrics"])
    p, _, accuracy = rates
    negative = c["fn"] + c["tn"]
    q = c["tn"] / negative if negative else None
    both = None not in (p, q)
    averages = dict(wheeze=p, no_wheeze=q, micro=accuracy, macro=(p + q) / 2 if both else None,
                    weighted_by_support=((c["tp"] + c["fn"]) * p + (c["tn"] + c["fp"]) * q)
                    / people["recordings"] if both else None)
    _require(_json(row["precision_averages"]) == _json(averages), "Incorrect precision averages")
    called, hit, alarm, possible = (row[k] for k in (
        "patients_with_calls", "patients_with_detections", "patients_with_false_alarms",
        "called_patients_with_negatives"))
    _require(_ints(called, hit, alarm, possible) and row["calls"] == c["tp"] + c["fp"]
             and max(hit, alarm) <= called <= min(people["patients"], hit + alarm)
             and alarm <= min(c["fp"], possible) and possible <= min(called, people["patients_with_negatives"])
             and called - possible <= people["patients"] - people["patients_with_negatives"]
             and hit <= min(c["tp"], people["patients_with_wheeze"])
             and bool(alarm) == bool(c["fp"]) and bool(hit) == bool(c["tp"])
             and row["patients_with_wheeze_missed_entirely"] == people["patients_with_wheeze"] - hit
             and row["sparse"] is (called < 10) and row["no_calls"] is (called == 0),
             "Patient coverage mismatch")
    _coverage(row, people, report["folds"], rows)
    upper = row["any_false_alarm_patient_risk_upper_95"]
    _require(_risk_limit(alarm, called, upper["patients_with_calls"])
             and _risk_limit(alarm, people["patients"], upper["all_patients"]), "Wrong risk limit")
    _bootstrap(row, ref)
    if name != "baseline":
        _paired(name, report, row, ref)
    return rates


def verify(report):
    _require(report["plan"] == record.manifest() and report["plan_sha256"] == record.fingerprint(),
             "Study sources or input pins differ from the plan")
    _require(re.fullmatch("[a-f0-9]{64}", report["predictions_sha256"]), "Missing prediction digest")
    _folds(report)
    _require(report["decisions"].keys() == RULES
             and report["ranking"].keys() == {"baseline", "primary", "format"}, "Wrong models")
    rates = {name: _decision(name, report) for name in ("baseline", "primary", "strict")}
    main, subset = (report["decisions"][s] for s in ("primary", "strict"))
    _require(all(subset[k] <= main[k] for k in ("patients_with_calls", "patients_with_detections",
             "patients_with_false_alarms", "called_patients_with_negatives", "most_detections_on_one_patient",
             "mean_patient_recall")), "Strict coverage exceeds primary")
    primary, strict = (report["decisions"][s]["goal"] for s in ("primary", "strict"))
    _require(report["primary_gains_both"] is (primary["higher_accuracy"] and primary["higher_recall"])
             and report["strict_nonempty_zero_fp"] is strict["precision_100_percent"],
             "Incorrect study verdict")
    for rank in report["ranking"].values():
        for key, pooled in (("average_precision", "positive_weighted_average_precision"),
                            ("roc_auc", "pair_weighted_roc_auc")):
            weights = [f["positives"] * (1 if key == "average_precision"
                                        else f["recordings"] - f["positives"]) for f in report["folds"]]
            values = [r[key] for r in rank["folds"]]
            _require(len(values) == 5 and all(_number(v) and 0 <= v <= 1 for v in values)
                     and isclose(sum(v * w for v, w in zip(values, weights)) / sum(weights), rank[pooled]),
                     "Invalid within-fold ranking or weights")
    return rates


def main():
    parser = argparse.ArgumentParser(prog="python -m examples.verify_smartped", description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=Path("reports"))
    directory = parser.parse_args().report_dir
    try:
        report = json.loads((directory / "smartped.json").read_bytes())
        rates = verify(report)
    except (OSError, TypeError, ValueError, KeyError, AttributeError, ZeroDivisionError) as exc:
        parser.exit(1, f"Could not verify SMART-Ped report: {exc}\n")
    print("SMART-Ped plan and aggregate checks passed. Refit to check predictions.")
    print("Rule        TP   FP  Precision   Recall  Accuracy  Children called")
    for name, (precision, recall, accuracy) in rates.items():
        row = report["decisions"][name]
        c = row["confusion"]
        prec = "undefined" if precision is None else f"{precision:.2%}"
        flag = " (sparse)" if row["sparse"] else ""
        print(f"{name:10} {c['tp']:3} {c['fp']:4} {prec:>10} {recall:8.2%} {accuracy:9.2%}  "
              f"{row['patients_with_calls']}{flag}")


if __name__ == "__main__":
    main()
