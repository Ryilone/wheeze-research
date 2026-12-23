"""Reconcile the SPRSound replication records using Python's standard library."""

import argparse
from itertools import combinations
from math import isclose, isfinite, nextafter, inf
from pathlib import Path

from examples import precision_bounds, verify_confirmation as audit
from examples.verify_reports import _require
from replication import record

MODELS = ("reference", "challenger")
RULES = ("primary", "strict")
CELLS = ("tp", "fp", "tn", "fn")
PEOPLE = ("patients_with_calls", "patients_with_detections", "patients_with_false_alarms")
SUPPORT = ("events", "positive_events", "patients_with_events", "patients_with_wheeze")
TRAIN = {"events": 6656, "wheezes": 482, "children": 243, "children_with_wheeze": 51}


def _number(x):
    return type(x) in (float, int) and isfinite(x)


def _check_ranking(rank, rules=None):
    values = [rank["percentiles"][str(q)] for q in (5, 50, 95, 99)]
    _require(record.is_digest(rank["sha256_float64_le"])
             and all(_number(x) for x in values) and values == sorted(values)
             and all(_number(rank[k]) and 0 <= rank[k] <= 1 for k in ("average_precision", "roc_auc")),
             "Invalid event ranking summary")
    # At a common cutoff, TP necessarily outrank TN, and FP outrank FN.
    # These bounds do not apply when pooling folds with different cutoffs.
    if rules is not None:
        for row in rules.values():
            recall, specificity = (row["metrics"][k] for k in ("sensitivity", "specificity"))
            _require(recall * specificity - 1e-12 <= rank["roc_auc"]
                     <= 1 - (1 - specificity) * (1 - recall) + 1e-12,
                     "AUC is incompatible with the decision counts")
        # All rows share the same scores and labels here. This check is
        # inapplicable to decisions that vary the threshold between folds.
        counts = [row["confusion"] for row in rules.values()]
        first = counts[0]
        precision_bounds.RankingBound(first["tp"] + first["fn"], first["tn"] + first["fp"],
                                      rank["average_precision"], [(c["tp"], c["fp"]) for c in counts])


def _support(counts):
    _require(counts.keys() == TRAIN.keys() and audit._ints(*counts.values()),
             "Invalid training cohort")
    n, p, kids, affected = (counts[k] for k in TRAIN)
    _require(0 < p < n and 0 < affected <= min(p, kids) and kids <= n, "Invalid fold support")
    return dict(zip(SUPPORT, (n, p, kids, affected)))


def _check_cuts(cuts, guard, n):
    _require(set(cuts) == set(MODELS), "Missing model cutoffs")
    for pair in cuts.values():
        strict = pair["strict"]
        _require(set(pair) == set(RULES) and _number(pair["primary"])
                 and (strict is None or (_number(strict) and strict >= pair["primary"])),
                 "Invalid rule cutoffs")
    strict = cuts["challenger"]["strict"]
    peak, margin = guard["maximum_negative"], guard["margin"]
    used = guard["events_for_margin"]
    _require(_number(peak) and audit._ints(used) and used <= n and
             ((used == 0 and margin is None and strict is None) or
              (used > 0 and _number(margin) and margin >= 0)), "Invalid strict calibration margin")
    if strict is not None:
        _require(strict == max(nextafter(peak, inf), peak + margin, cuts["challenger"]["primary"]),
                 "Strict cutoff differs from the training margin")


def _rules(rows, test, cuts=None, calibration=False):
    cohort = dict(cycles=test["events"], positive_cycles=test["positive_events"],
                  patients=test["patients_with_events"])
    _require(set(rows) == set(RULES), "Missing ordinary or strict decisions")
    for name, row in rows.items():
        audit._row(name, row, cohort)
        missed = test["patients_with_wheeze"] - row["patients_with_detections"]
        _require(0 <= missed <= row["confusion"]["fn"], "Inconsistent count of missed children")
        if cuts is not None and cuts[name] is None:
            _require(row["calls"] == 0, "Calls without a cutoff")
    ordinary, strict = rows["primary"], rows["strict"]
    if calibration and cuts["strict"] is not None:
        _require(strict["nonempty_zero_false_alarms"], "Strict calibration failed")
    removed = [ordinary["calls"] - strict["calls"]]
    removed.extend(ordinary["confusion"][k] - strict["confusion"][k] for k in ("tp", "fp"))
    _require(all(0 <= ordinary[key] - strict[key] <= limit
                 for key, limit in zip(PEOPLE, removed, strict=True))
             and strict["most_detections_on_one_patient"] <= ordinary["most_detections_on_one_patient"],
             "Strict decisions cannot be a subset of ordinary calls")


def _add_rows(total, parts):
    """Annual releases and outer patient groups each form disjoint partitions."""
    for cell in CELLS:
        _require(total["confusion"][cell] == sum(r["confusion"][cell] for r in parts),
                 "Pooled counts disagree with the component groups")
    _require(all(total[key] == sum(r[key] for r in parts) for key in PEOPLE)
             and total["most_detections_on_one_patient"] ==
             max(r["most_detections_on_one_patient"] for r in parts), "Patient totals disagree")


def _summary(rows, test, cuts=None, calibration=False):
    _require(set(rows) == set(MODELS), "Missing model summary")
    for key, row in rows.items():
        _require(record.is_digest(row["prediction_sha256"]), "Missing prediction fingerprint")
        _check_ranking(row["ranking"], row["decisions"] if cuts else None)
        _rules(row["decisions"], test, cuts and cuts[key], calibration)


def _uncertainty(row, test, baseline=None):
    c = row["confusion"]
    patients = test["patients_with_events"]
    affected = test["patients_with_wheeze"]
    missed = row["patients_with_wheeze_missed_entirely"]
    recall = row["mean_patient_recall"]
    detected = row["patients_with_detections"]
    _require(audit._ints(missed) and missed + detected == affected and missed <= c["fn"],
             "Incorrect number of children missed")
    # Each detected child has recall at least 1/(1 + their missed events).
    # Each fully missed child uses at least one FN. Apply the harmonic mean bound.
    minimum = detected**2 / (affected * (detected + c["fn"] - missed)) if detected else 0
    _require(_number(recall) and 0 <= recall <= detected / affected
             and minimum <= recall + 1e-12 and (recall == 0) == (c["tp"] == 0)
             and (recall == 1) == (c["fn"] == 0), "Incorrect child recall or coverage")
    limits = row["any_false_alarm_per_patient_upper_95"]
    alarms = row["patients_with_false_alarms"]
    peak = row["most_false_alarms_on_one_patient"]
    _require(audit._ints(peak) and peak <= c["fp"] and peak + alarms - 1 <= c["fp"] <= peak * alarms
             and audit._risk_limit(alarms, patients, limits["all_patients"])
             and audit._risk_limit(alarms, row["patients_with_calls"], limits["patients_with_calls"]),
             "Incorrect child false alarm counts or bounds")
    boot = row["bootstrap"]
    boundary = c["tp"] == 0 or c["fp"] == 0
    usable, defined = boot["draws_with_both_classes"], boot["draws_with_precision"]
    _require(boot["seed"] == 42 and boot["draws"] == 10000 and audit._ints(usable, defined)
             and 0 < usable <= 10000 and defined <= usable
             and (row["calls"] != 0 or defined == 0)
             and boot["precision_interval_suppressed_at_boundary"] is boundary,
             "Invalid resample support or boundary flag")
    audit._intervals("event", boot["percentile_95"], paired=False,
                     suppress_precision=boundary or not defined)
    for cell, metric, fixed in (("tp", "sensitivity", 0), ("fn", "sensitivity", 1),
                                ("fp", "specificity", 1), ("tn", "specificity", 0)):
        if not c[cell]:
            _require(boot["percentile_95"][metric] == [fixed, fixed],
                     "Interval contradicts a zero cell")
    if row["patients_with_calls"] == patients:
        _require(defined == usable, "Every draw must have calls")
    if baseline is None:
        return
    other = baseline["bootstrap"]
    both = boot["draws_with_both_precisions"]
    _require(audit._ints(both) and other["draws_with_both_classes"] == usable
             and max(0, defined + other["draws_with_precision"] - usable)
             <= both <= min(defined, other["draws_with_precision"]), "Inconsistent paired draws")
    audit._intervals("event change", boot["paired_change_95"], paired=True,
                     suppress_precision=boundary or other["precision_interval_suppressed_at_boundary"]
                     or not both)
    old = baseline["metrics"]
    delta = {k: x - old[k] if None not in (x, old[k]) else None for k, x in row["metrics"].items()}
    _require(audit._json(delta) == audit._json(row["change_from_reference"]),
             "Inconsistent paired differences")
    changes = row["changed_calls"]
    for cell, rest, gain, loss in (("tp", "fn", "new_detections", "lost_detections"),
                                   ("fp", "tn", "new_false_alarms", "removed_false_alarms")):
        old = baseline["confusion"]
        _require(audit._ints(changes[gain], changes[loss])
                 and changes[gain] <= old[rest] and changes[loss] <= old[cell]
                 and c[cell] == old[cell] + changes[gain] - changes[loss],
                 "Impossible switch counts")
        suffix = "detections" if cell == "tp" else "false_alarms"
        for field in ("patients_with_" + suffix, "most_" + suffix + "_on_one_patient"):
            _require(-changes[loss] <= row[field] - baseline[field] <= changes[gain],
                     "Person counts changed more than the calls")
    # With no gains a paired resample cannot improve, and vice versa.
    tp, fp = changes["new_detections"], changes["new_false_alarms"]
    lost, removed = changes["lost_detections"], changes["removed_false_alarms"]
    _require(-(lost + removed) <= row["patients_with_calls"] - baseline["patients_with_calls"]
             <= tp + fp, "Impossible change in the number of children called")
    if not (tp or fp or lost or removed):
        _require(all(interval in (None, [0, 0]) for interval in boot["paired_change_95"].values()),
                 "Identical decisions require zero changes on every draw")
    for key, gains, losses in (("sensitivity", tp, lost), ("specificity", removed, fp),
                               ("accuracy", tp + removed, lost + fp)):
        lo, hi = boot["paired_change_95"][key]
        _require((gains or hi <= 0) and (losses or lo >= 0), "Interval contradicts paired changes")


def _paired(report, test, cuts=None):
    rows = report["decisions"]
    _require(set(rows) == set(MODELS), "Missing a model comparison")
    ref = rows["reference"]
    for name, rules in rows.items():
        _rules(rules, test, cuts and cuts[name])
        for rule, row in rules.items():
            c = row["confusion"]
            expected = audit._goal(c, ref["primary"]["confusion"])
            _require(audit._json(row["goal_vs_reference_primary"]) == audit._json(expected),
                     "Incorrect joint target assessment")
            ppv = row["metrics"]["precision"]
            npv = c["tn"] / (c["tn"] + c["fn"]) if c["tn"] + c["fn"] else None
            both = ppv is not None and npv is not None
            weighted = (ppv * (c["tp"] + c["fn"]) + npv * (c["tn"] + c["fp"])) if both else None
            averages = {"wheeze": ppv, "no_wheeze": npv, "micro": row["metrics"]["accuracy"],
                        "macro": (ppv + npv) / 2 if both else None,
                        "weighted_by_support": weighted / sum(c.values()) if both else None}
            _require(audit._json(averages) == audit._json(row["precision_averages"]),
                     "Inconsistent precision averages")
            _uncertainty(row, test, ref[rule] if name == "challenger" else None)
        ordinary, strict = rules["primary"], rules["strict"]
        a, b = ordinary["bootstrap"], strict["bootstrap"]
        _require(a["draws_with_both_classes"] == b["draws_with_both_classes"]
                 and b["draws_with_precision"] <= a["draws_with_precision"]
                 and b.get("draws_with_both_precisions", 0) <= a.get("draws_with_both_precisions", 0)
                 and strict["mean_patient_recall"] <= ordinary["mean_patient_recall"]
                 and strict["most_false_alarms_on_one_patient"] <= ordinary["most_false_alarms_on_one_patient"],
                 "Inconsistent strict support or resampling")
    new = rows["challenger"]
    limits = new["primary"]["bootstrap"]["paired_change_95"]
    _require(report["both_lower_endpoints_positive"] is all(
        limits[k][0] > 0 for k in ("sensitivity", "accuracy"))
        and report["strict_more_detections"] is (
            new["strict"]["confusion"]["tp"] > ref["strict"]["confusion"]["tp"]),
        "Incorrect comparison verdict")


def check_training(training, reference_dir):
    record.check_plan(training, reference_dir)
    data = training["validation"]
    _require(data["training"] == TRAIN and len(data["outer_folds"]) == 5
             and set(data["calibration"]) == {"4", "5"}, "Incomplete training procedure")
    pool = _support(data["training"])
    groups = data["outer_folds"]
    for fold in groups:
        test = _support(fold["held"])
        _support(fold["fit"])
        _require(all(fold["fit"][k] + fold["held"][k] == TRAIN[k] for k in TRAIN),
                 "Fold sizes do not partition the training set")
        _check_cuts(fold["cutoffs"], fold["guard"], fold["fit"]["events"])
        _summary(fold["held_results"], test, fold["cutoffs"])
    _require(all(sum(f["held"][k] for f in groups) == TRAIN[k] for k in TRAIN),
             "Outer groups do not cover the training cohort")
    cuts = data["calibration_cutoffs"]
    _check_cuts(cuts, data["guard"], TRAIN["events"])
    for scores in data["calibration"].values():
        _summary(scores, pool, cuts, calibration=True)
    any_false = any(z["challenger"]["decisions"]["primary"]["confusion"]["fp"]
                    for z in data["calibration"].values())
    _require(any_false == (cuts["challenger"]["primary"] <= data["guard"]["maximum_negative"]),
             "Maximum negative disagrees with the primary calls")
    _summary(data["nested"], pool)
    _paired(training["nested_comparison"], pool)
    for name, model in data["nested"].items():
        _require(model["ranking"] == data["calibration"]["5"][name]["ranking"],
                 "Five-fold calibration did not reuse the outer scores")
        for rule, row in model["decisions"].items():
            _add_rows(row, [f["held_results"][name]["decisions"][rule] for f in groups])
            paired = training["nested_comparison"]["decisions"][name][rule]
            _require(all(row[k] == paired[k] for k in row), "Incorrect nested comparisons")


def _evaluation(report, cuts):
    test = report["test"]
    n, p, kids, affected = (test[k] for k in SUPPORT)
    _require(audit._ints(n, p, kids, affected) and 0 < p < n and 0 < affected <= min(kids, p)
             and kids <= n and test["prevalence"] == p / n, "Invalid test cohort")
    audit._metrics("always negative", dict(tp=0, tn=n-p, fn=p, fp=0),
                   dict(cycles=n, positive_cycles=p), report["always_negative"])
    _paired(report, test, cuts)
    sizes = None
    for name in MODELS:
        _check_ranking(report["ranking"][name], report["decisions"][name])
        _require(record.is_digest(report["predictions_sha256"][name]), "Missing test fingerprint")
        for row in report["decisions"][name].values():
            groups = row["by_event_type"]
            _require(set(groups) == audit._TYPES, "Missing event types")
            for counts in groups.values():
                _require(audit._ints(counts["events"], counts["calls"])
                         and counts["calls"] <= counts["events"], "Invalid event-type counts")
            support = audit._groups(name, row, {k: x for k, x in groups.items() if x["events"]},
                                    events=True)
            _require(sizes is None or sizes == support, "Models disagree on event types")
            sizes = support
        primary = report["decisions"][name]["primary"]["by_event_type"]
        strict = report["decisions"][name]["strict"]["by_event_type"]
        _require(all(strict[k]["calls"] <= primary[k]["calls"] for k in primary),
                 "Strict calls exceed ordinary ones within a sound category")


def _pool(report):
    combined, parts = report["combined"], list(report["years"].values())
    _require(all(combined["test"][k] == sum(r["test"][k] for r in parts) for k in SUPPORT),
             "Combined event or child counts differ from the annual totals")
    for name in MODELS:
        for rule in RULES:
            row = combined["decisions"][name][rule]
            items = [r["decisions"][name][rule] for r in parts]
            _add_rows(row, items)
            _require(row["most_false_alarms_on_one_patient"] ==
                     max(v["most_false_alarms_on_one_patient"] for v in items),
                     "Incorrect concentration of false alarms")
            average = sum(r["test"]["patients_with_wheeze"] * v["mean_patient_recall"]
                          for r, v in zip(parts, items, strict=True))
            _require(isclose(average / combined["test"]["patients_with_wheeze"],
                             row["mean_patient_recall"]), "Incorrect mean child recall")
            for kind, counts in row["by_event_type"].items():
                for key in ("events", "calls"):
                    _require(counts[key] == sum(v["by_event_type"][kind][key] for v in items),
                             "Pooled and annual event types disagree")
            if name == "challenger":
                for key, value in row["changed_calls"].items():
                    _require(value == sum(v["changed_calls"][key] for v in items),
                             "Inconsistent annual change counts")


def check_evaluation(training, receipt, predictions, report):
    _require(receipt == record.receipt(training, receipt["content_sha256"]),
             "Receipt does not match training")
    for item in predictions, report:
        _require(item["training_sha256"] == record.fingerprint(training)
                 and item["inputs_sha256"] == record.fingerprint(receipt)
                 and set(item["years"]) == set(record.YEARS), "Broken record chain")
    _require(predictions["parameters_sha256"] == training["parameters_sha256"]
             and predictions["cutoffs"] == training["cutoffs"]
             and predictions["shared_patient_ids"] == predictions["repeated_decoded_waves"] == 0
             and report["prediction_record_sha256"] == record.fingerprint(predictions),
             "Predictions differ from the study lock")
    for year in record.YEARS:
        plan = training["cohort"]["years"][year]
        before, after = predictions["years"][year], report["years"][year]
        counts = before["audit"]
        _require(audit._ints(*counts.values()) and counts["recordings"] == plan["eligible"]
                 and counts["patients"] == plan["children"]
                 and 0 < counts["patients_with_events"] <= counts["patients"]
                 and counts["patients_with_events"] <= counts["recordings_with_events"]
                 <= min(counts["events"], counts["recordings"])
                 and counts["events_overlapping_an_earlier_event"] <= counts["events"]
                 and counts["ends_clipped_by_at_most_one_ms"] <= counts["events"]
                 and all(counts[k] == after["test"][k] for k in ("patients_with_events", "events"))
                 and before["predictions_sha256"] == after["predictions_sha256"],
                 f"Coverage or predictions differ for {year}")
        _evaluation(after, training["cutoffs"])
    _evaluation(report["combined"], training["cutoffs"])
    _pool(report)


def verify_files(directory, reference_dir=None, *, training_only=False):
    reference_dir = record.ROOT / "reports" if reference_dir is None else reference_dir
    training = record.read(directory, record.TRAINING)
    check_training(training, reference_dir)
    if training_only:
        return training
    receipt, predictions, report = (record.read(directory, name) for name in record.FILES[1:])
    check_evaluation(training, receipt, predictions, report)
    return report


def check_audit(data, report):
    """Verify the optional patch audit against the study coverage, without reading audio."""
    counts = {"icbhi_train": 526, "hf_fit": 2777, "spr_2022_train": 1949, "spr_2022_inter": 355}
    counts.update({k: v["eligible"] for k, v in record.design()["years"].items()})
    groups = data["groups"]
    _require(data["inputs_sha256"] == report["inputs_sha256"] and groups.keys() == counts.keys(),
             "Patch audit does not match the evaluated releases")
    for key, row in groups.items():
        _require(audit._ints(row["recordings"], row["with_patches"], row["unique_patches"])
                 and row["with_patches"] <= row["recordings"] == counts[key]
                 and bool(row["with_patches"]) == bool(row["unique_patches"]),
                 "Invalid patch audit coverage")
    pairs = {f"{a}_vs_{b}": min(groups[a]["unique_patches"], groups[b]["unique_patches"])
             for a, b in combinations(counts, 2) if b in record.YEARS}
    within = {year: groups[year]["unique_patches"] for year in record.YEARS}
    for key, limits in (("shared_between_groups", pairs),
                        ("shared_between_children_within_release", within)):
        values = data[key]
        _require(values.keys() == limits.keys() and audit._ints(*values.values())
                 and all(n <= limits[k] for k, n in values.items()),
                 "Missing or invalid patch comparisons")


def table(report):
    test = report["test"]
    print(f'{test["events"]:,} events from {test["patients_with_events"]} children'
          f'  |  {test["positive_events"]:,} wheezes')
    print("Decision                TP    FP    FN     TN   Precision   Recall  Accuracy  Children called")
    for name in MODELS:
        for rule in RULES:
            row = report["decisions"][name][rule]
            c, m = row["confusion"], row["metrics"]
            p = "undefined" if m["precision"] is None else f'{m["precision"]:.2%}'
            print(f'{name.title() + " " + rule:21} {c["tp"]:4} {c["fp"]:5} {c["fn"]:5}'
                  f' {c["tn"]:6} {p:>11} {m["sensitivity"]:8.2%} {m["accuracy"]:9.2%}'
                  f' {row["patients_with_calls"]:>9}')


def main():
    parser = argparse.ArgumentParser(prog="python -m examples.verify_replication", description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=record.ROOT / "reports")
    parser.add_argument("--reference-dir", type=Path, default=record.ROOT / "reports")
    parser.add_argument("--training-only", action="store_true")
    args = parser.parse_args()
    try:
        result = verify_files(args.report_dir, args.reference_dir, training_only=args.training_only)
    except (OSError, KeyError, IndexError, TypeError, ValueError, ArithmeticError, AttributeError) as exc:
        parser.exit(1, f"Cannot verify the SPRSound replication. {exc}\n")
    print("Source manifest, training totals and decision checks passed. No models were retrained.")
    if args.training_only:
        print("2022 nested training comparison only")
        for name, rules in result["nested_comparison"]["decisions"].items():
            for key, row in rules.items():
                print(name, key, row["confusion"])
    else:
        for year, row in [("2023–2025", result["combined"]), *result["years"].items()]:
            print(f"\nSPRSound {year}", end="  |  ")
            table(row)
        print()
        print(precision_bounds.explanation(result["combined"]))
        print("Checked saved aggregate counts, record links and bounds. Research only.")


if __name__ == "__main__":
    main()
