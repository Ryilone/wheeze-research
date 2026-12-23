"""Reconcile confirmation_stress.json and confirmation.json without ML dependencies."""

import argparse
import hashlib
import json
import re
from math import comb, fsum, isclose, isfinite
from pathlib import Path

from examples.verify_reports import _recount, _require
from wheeze import protocol
from wheeze.confirmation_figure import figure


_TRANSFER = dict(tp=430, fp=444, tn=1823, fn=176)
_ICBHI_ONLY = dict(tp=373, fp=426, tn=1841, fn=233)
_FIELDS = {"icbhi": ("cycles", "positive_cycles", "patients"),
           "sprsound": ("events", "positive_events", "patients_with_events")}
_RULES = {"icbhi": ("primary", "confirmed", "strict"), "sprsound": ("primary", "strict")}
_PEOPLE = ("patients_with_calls", "patients_with_detections", "patients_with_false_alarms")
_POSITIVE = {"Wheeze", "Wheeze+Crackle"}
_TYPES = _POSITIVE | {"Normal", "Fine Crackle", "Coarse Crackle", "Stridor", "Rhonchi"}


def _json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _ints(*values):
    return all(type(n) is int and n >= 0 for n in values)


def _cohort(source, data, *, outer=False):
    n, p, patients = (data[k] for k in _FIELDS[source])
    _require(_ints(n, p, patients) and 0 < p < n and 0 < patients <= n,
             f"Invalid {source} cohort")
    if not outer:
        affected = data["patients_with_wheeze"]
        _require(_ints(affected) and 0 < affected <= min(patients, p) and data["prevalence"] == p / n,
                 f"Invalid {source} prevalence or wheezing patient count")
        if source == "sprsound":
            files, contributing = data["recordings"], data["recordings_with_events"]
            _require(_ints(files, contributing) and patients <= contributing <= min(n, files),
                     "Inconsistent SPRSound recording counts")
    return dict(cycles=n, positive_cycles=p, patients=patients)


def _metrics(name, counts, cohort, metrics):
    _require(counts.keys() == _TRANSFER.keys() and all(
        x is None or type(x) in (float, int) for x in metrics.values()
    ), f"Malformed counts or metrics for {name}")
    _recount(name, counts, cohort, metrics)


def _row(name, row, cohort):
    c = row["confusion"]
    _metrics(name, c, cohort, row["metrics"])
    tp, fp = c["tp"], c["fp"]
    calls = tp + fp
    _require(_ints(row["calls"]) and row["calls"] == calls
             and row["call_fraction"] == calls / cohort["cycles"]
             and row["nonempty_zero_false_alarms"] is (tp > 0 and fp == 0),
             f"Incorrect call summary for {name}")
    people, detected, alarms = (row[k] for k in _PEOPLE)
    peak = row["most_detections_on_one_patient"]
    _require(_ints(people, detected, alarms, peak)
             and max(detected, alarms) <= people <= min(cohort["patients"], detected + alarms)
             and bool(alarms) == bool(fp) and alarms <= fp and detected <= tp
             and peak <= tp and peak + detected - 1 <= tp <= peak * detected,
             f"Incorrect patient counts for {name}")


def _available(source, selection):
    """A confirmed call may use either transfer cutoff. Strict needs the strict cutoff."""
    if selection is None:  # Pooled nested counts have no common cutoff.
        return dict.fromkeys(_RULES[source], True)
    cuts = selection["cutoffs" if source == "icbhi" else "sprsound_cutoffs"]
    keys = {"primary", "phase", "transfer_primary", "transfer_high", "transfer_strict"}
    _require(cuts.keys() == (keys if source == "icbhi" else set(_RULES[source])) and all(
        x is None or (type(x) in (int, float) and isfinite(x)) for x in cuts.values()
    ), f"Invalid {source} thresholds")
    if source == "sprsound":
        return {k: cuts[k] is not None for k in _RULES[source]}
    primary = cuts["primary"] is not None and cuts["transfer_primary"] is not None
    phase = cuts["phase"]
    _require(phase is None or 0.6 <= phase <= 1, "Invalid phase threshold")
    supported = primary and phase is not None
    strict = supported and cuts["transfer_strict"] is not None
    confirmed = strict or (supported and cuts["transfer_high"] is not None)
    return dict(primary=primary, confirmed=confirmed, strict=strict)


def _rules(name, source, rows, cohort, selection=None, *, outer=False):
    """An unavailable event rule is null except in nested folds, where it misses every event."""
    available = _available(source, selection)
    _require(rows.keys() == available.keys(), f"Unexpected rules for {name}")
    _require(outer or available["primary"], f"Missing primary cutoff for {name}")
    previous = None
    for rule, enabled in available.items():
        row = rows[rule]
        label = f"{name} {rule}"
        if source == "sprsound" and not outer and not enabled:
            _require(row is None, f"Unavailable cutoff used for {label}")
            continue
        _require(row is not None, f"Missing decision for {label}")
        _row(label, row, cohort)
        _require(enabled or row["calls"] == 0, f"Calls without cutoff for {label}")
        if previous is not None:
            _require(all(row["confusion"][k] <= previous["confusion"][k] for k in ("tp", "fp")),
                     f"Calls are not nested for {label}")
        previous = row


def _nested(source, stress, cohort):
    folds = stress["outer_folds"]
    _require(_json([f["outer_fold"] for f in folds]) == _json(list(range(5))),
             "Expected five distinct ordered outer folds")
    total = dict.fromkeys(cohort, 0)
    for f in folds:
        part = _cohort(source, f[source], outer=True)
        _rules(f"{source} fold {f['outer_fold']}", source, f[source]["decisions"], part, f, outer=True)
        for key in total:
            total[key] += part[key]
    _require(total == cohort, f"Outer folds do not cover {source} training cohort")
    _rules(f"pooled {source}", source, stress[source], cohort)
    for rule, row in stress[source].items():
        parts = [f[source]["decisions"][rule] for f in folds]
        peak = "most_detections_on_one_patient"
        _require(all(sum(p["confusion"][k] for p in parts) == row["confusion"][k] for k in _TRANSFER)
                 and all(sum(p[k] for p in parts) == row[k] for k in _PEOPLE)
                 and max(p[peak] for p in parts) == row[peak],
                 f"Nested totals disagree for {source} {rule}")
    if source == "icbhi":
        old = stress["transfer_primary"]
        _row("nested transfer", old, cohort)
        for fold in folds:
            ref = fold[source]["transfer_primary"]
            _row("outer transfer", ref, _cohort(source, fold[source], outer=True))
            _require(fold["cutoffs"]["transfer_primary"] is not None or not ref["calls"],
                     "Nested transfer calls without cutoff")
        for k, value in old["confusion"].items():
            _require(value == sum(f[source]["transfer_primary"]["confusion"][k] for f in folds),
                     "Nested transfer totals disagree")
        paired = stress["primary_comparison"]
        _require(all(paired[k] == v for k, v in stress[source]["primary"].items()),
                 "Nested primary differs in the paired analysis")
        _require(paired["change_from_reference"] == {
            k: v - old["metrics"][k] if None not in (v, old["metrics"][k]) else None
            for k, v in paired["metrics"].items()
        }, "Wrong nested changes")
        timing = stress["icbhi_timing"]
        _require(set(timing) == {"confirmed", "strict"}, "Missing nested timing check")
        fields = {"with_timing", "timing_unavailable", "center_overlaps",
                  "center_fully_covered", "overlaps_after_half_cycle_shift"}
        for name, row in timing.items():
            n = row["with_timing"]
            extra = {"expected_overlaps_uniform_cell"}
            hits = stress[source][name]["confusion"]["tp"]
            expected = row["expected_overlaps_uniform_cell"]
            if name == "strict":
                extra.add("centers_needing_edge_flank")
                edges = row["centers_needing_edge_flank"]
                _require(_ints(edges) and edges <= hits, "Invalid strict edge count")
            _require(set(row) == fields | extra and _ints(*(row[k] for k in fields))
                     and n + row["timing_unavailable"] == hits
                     and type(expected) in (int, float) and 0 <= expected <= n
                     and row["center_fully_covered"] <= row["center_overlaps"] <= n
                     and row["overlaps_after_half_cycle_shift"] <= n,
                     "Inconsistent nested timing check")
        _require(all(timing["strict"][k] <= timing["confirmed"][k]
                     for k in ("timing_unavailable", "with_timing")),
                 "Strict timing support exceeds confirmed support")


def _goal(c, reference):
    tp, fp = c["tp"], c["fp"]
    recall = tp > reference["tp"]
    accuracy = tp + c["tn"] > reference["tp"] + reference["tn"]
    perfect, high = tp > 0 and fp == 0, tp > 0 and tp >= 99 * fp
    return dict(higher_recall=recall, higher_accuracy=accuracy, precision_100_percent=perfect,
                precision_at_least_99_percent=high, all_three=perfect and recall and accuracy,
                all_three_at_99_percent=high and recall and accuracy)


def _ranking_limits(report, reference):
    """Check the published threshold claims without selecting a new threshold."""
    ranking = report["descriptive_ranking_limits"]
    bound = report["descriptive_evidence_limits"]
    positives = reference["tp"] + reference["fn"]
    negatives = reference["tn"] + reference["fp"]
    zero = ranking["most_true_positives_at_zero_fp"]
    high = ranking["most_true_positives_at_99_percent"]
    _require(_ints(zero, high) and zero <= high <= bound["tp_upper_bound_at_99_percent"]
             and zero <= bound["tp_upper_bound_at_zero_fp"]
             and ranking["max_recall_at_zero_fp"] == zero / positives
             and ranking["max_recall_at_99_percent"] == high / positives,
             "Inconsistent recall limits for the primary ranking")
    best = ranking["highest_precision_with_both_improvements"]
    c = ranking["counts_at_highest_precision"]
    if c is None:
        _require(best is None, "Precision without an improving threshold")
    else:
        _require(c.keys() == reference.keys() and _ints(*c.values())
                 and c["tp"] + c["fn"] == positives and c["tn"] + c["fp"] == negatives
                 and c["tp"] > reference["tp"] and c["tp"] + c["tn"] > reference["tp"] + reference["tn"]
                 and best == c["tp"] / (c["tp"] + c["fp"])
                 and best <= bound["precision_upper_bound_with_both_improvements"],
                 "Best improving threshold disagrees with its counts or evidence limits")
    meets_99 = c is not None and c["tp"] >= 99 * c["fp"]
    _require(ranking["any_point_meets_all_three"] is (zero > reference["tp"])
             and (best == 1) == (zero > reference["tp"])
             and ranking["any_point_meets_all_three_at_99_percent"] is meets_99
             and (not meets_99 or c["tp"] <= high),
             "Joint precision claim disagrees with the primary ranking")
    primary = report["decisions"]["primary"]
    goals = _goal(primary["confusion"], reference)
    if goals["higher_recall"] and goals["higher_accuracy"]:
        _require(best is not None and best >= primary["metrics"]["precision"],
                 "Reported ranking misses the primary operating point")


def _bounds(report, reference):
    """Cross-check a retrospective limit against the decisions actually observed."""
    bound = report["descriptive_evidence_limits"]
    limits = bound["tp_upper_bound_by_fp_budget_from_zero"]
    positives = reference["tp"] + reference["fn"]
    negatives = reference["tn"] + reference["fp"]
    _require(_ints(*limits) and len(limits) == min(positives // 99, negatives) + 1
             and limits == sorted(limits) and limits[-1] <= positives,
             "Invalid false alarm budgets")
    ceiling = max(n for i, n in enumerate(limits) if n >= 99 * i)
    _require(limits[0] == bound["tp_upper_bound_at_zero_fp"]
             and ceiling == bound["tp_upper_bound_at_99_percent"], "Evidence bounds disagree")
    errors = bound["minimum_total_errors_lower_bound"]
    _require(_ints(errors) and errors <= min(positives - limits[0], negatives),
             "Invalid lower bound on classification errors")
    for row in report["decisions"].values():
        c = row["confusion"]
        _require(c["fp"] + c["fn"] >= errors, "Fewer errors than the evidence allows")
        goals = _goal(c, reference)
        if c["fp"] < len(limits):
            _require(c["tp"] <= limits[c["fp"]], "More true positives than the evidence allows")
        if goals["higher_recall"]:
            _require(bound["minimum_fp_for_higher_recall_lower_bound"] <= c["fp"],
                     "Fewer false alarms than the evidence allows")
            if goals["higher_accuracy"]:
                _require(row["metrics"]["precision"] <= bound["precision_upper_bound_with_both_improvements"],
                         "Precision exceeds the evidence bound")


def _intervals(name, values, *, paired, suppress_precision):
    """Check interval structure and support. Raw patient draws are private."""
    expected = {"precision", "sensitivity", "specificity", "f1", "balanced_accuracy", "accuracy"}
    _require(values.keys() == expected, f"Missing or unexpected intervals for {name}")
    for metric, interval in values.items():
        if metric == "precision" and suppress_precision:
            _require(interval is None, f"Unsupported precision interval for {name}")
            continue
        _require(isinstance(interval, list) and len(interval) == 2
                 and all(type(x) in (float, int) for x in interval)
                 and (-1 if paired else 0) <= interval[0] <= interval[1] <= 1,
                 f"Invalid {metric} interval for {name}")


def _risk_limit(events, total, upper):
    """Check a one-sided 95% exact bound by the binomial CDF, without SciPy."""
    if not total:
        return events == 0 and upper is None
    if type(upper) not in (float, int) or not 0 <= upper <= 1:
        return False
    if events == total:
        return upper == 1
    tail = fsum(comb(total, i) * upper ** i * (1 - upper) ** (total - i)
                for i in range(events + 1))
    return isclose(tail, 0.05, abs_tol=1e-12)


def _assessment(name, row, test, source, previous=None):
    c = row["confusion"]
    tp, fp, tn, fn = (c[k] for k in ("tp", "fp", "tn", "fn"))
    positive = tp / (tp + fp) if tp + fp else None
    negative = tn / (tn + fn) if tn + fn else None
    both = positive is not None and negative is not None
    n = sum(c.values())
    expected = dict(wheeze=positive, no_wheeze=negative, micro=(tp + tn) / n,
                    macro=(positive + negative) / 2 if both else None,
                    weighted_by_support=((tp + fn) * positive + (tn + fp) * negative) / n if both else None)
    _require(_json(row["precision_averages"]) == _json(expected), f"Incorrect precision for {name}")
    missed = row["patients_with_wheeze_missed_entirely"]
    mean = row["mean_patient_recall"]
    _require(_ints(missed) and missed + row["patients_with_detections"] == test["patients_with_wheeze"]
             and type(mean) in (float, int)
             and 0 <= mean <= row["patients_with_detections"] / test["patients_with_wheeze"]
             and (mean == 0) == (tp == 0) and (mean == 1) == (fn == 0)
             and row["patient_call_fraction"] == row["patients_with_calls"] / test[_FIELDS[source][2]],
             f"Incorrect patient summary for {name}")
    limits = row["any_false_alarm_per_patient_upper_95"]
    alarms = row["patients_with_false_alarms"]
    _require(_risk_limit(alarms, test[_FIELDS[source][2]], limits["all_patients"])
             and _risk_limit(alarms, row["patients_with_calls"], limits["patients_with_calls"]),
             f"Incorrect patient false alarm limit for {name}")
    boot = row["bootstrap"]
    boundary = tp == 0 or fp == 0
    draws, usable, defined = (boot[k] for k in ("draws", "draws_with_both_classes", "draws_with_precision"))
    _require(_ints(draws, usable, defined) and draws == 2000 and boot["seed"] == 42
             and 0 < usable <= draws and defined <= usable
             and boot["precision_interval_suppressed_at_boundary"] is boundary
             and (tp + fp > 0 or defined == 0),
             f"Unsupported precision interval for {name}")
    _intervals(name, boot["percentile_95"], paired=False, suppress_precision=boundary or not defined)
    if previous is not None:
        ref = previous["confusion"]
        flips = row["changed_calls"]
        for cell, other, added, lost in (("tp", "fn", "new_detections", "lost_detections"),
                                        ("fp", "tn", "new_false_alarms", "removed_false_alarms")):
            _require(_ints(flips[added], flips[lost]) and flips[added] <= ref[other]
                     and flips[lost] <= ref[cell]
                     and c[cell] == ref[cell] + flips[added] - flips[lost],
                     f"Impossible paired counts for {name}")
        old = previous["metrics"]
        changes = {k: v - old[k] if None not in (v, old[k]) else None for k, v in row["metrics"].items()}
        _require(_json(changes) == _json(row["change_from_reference"]), f"Wrong rerun change for {name}")
        paired = boot["draws_with_both_precisions"]
        baseline = previous["bootstrap"]
        _require(_ints(paired) and usable == baseline["draws_with_both_classes"]
                 and max(0, defined + baseline["draws_with_precision"] - usable)
                 <= paired <= min(defined, baseline["draws_with_precision"]),
                 f"Incorrect paired draw count for {name}")
        suppress = boundary or baseline["precision_interval_suppressed_at_boundary"] or not paired
        _intervals(name, boot["paired_change_95"], paired=True, suppress_precision=suppress)


def _groups(name, row, groups, *, events=False, microphones=False):
    """Rebuild the complete confusion matrix, including single-class and empty strata."""
    totals = dict.fromkeys(_TRANSFER, 0)
    support = {}
    for key, part in groups.items():
        if events:
            n, calls = part["events"], part["calls"]
            _require(key in _TYPES and _ints(n, calls) and 0 < n and calls <= n,
                     f"Invalid event type for {name}")
            c = dict(tp=calls, fn=n - calls) if key in _POSITIVE else dict(fp=calls, tn=n - calls)
            support[key] = n
        else:
            c = part["confusion"]["calls"] if microphones else part["confusion"]
            n, p, people = support[key] = tuple(part[k] for k in _FIELDS["icbhi"])
            _require(c.keys() == totals.keys() and _ints(n, p, people, *c.values())
                     and sum(c.values()) == n and c["tp"] + c["fn"] == p
                     and ((microphones and n == people == 0) or 0 < people <= n),
                     f"Invalid subgroup for {name} {key}")
        for cell, value in c.items():
            totals[cell] += value
    _require(totals == row["confusion"], f"Subgroup totals disagree for {name}")
    return support


def _goals(result, held):
    previous = result["previous"]
    _row("transfer rerun", previous, held)
    _assessment("transfer rerun", previous, result["test"], "icbhi")
    rerun = previous["confusion"]
    _require(_json(result["frozen_transfer_reference"]) == _json(_TRANSFER)
             and result["previous_reproduced"] is (rerun == _TRANSFER), "Wrong transfer reference")
    negative = dict(tp=0, fp=0, tn=_TRANSFER["tn"] + _TRANSFER["fp"], fn=_TRANSFER["tp"] + _TRANSFER["fn"])
    _metrics("always negative", negative, held, result["always_negative"])
    references = dict(transfer=_TRANSFER, transfer_rerun=rerun, icbhi_only=_ICBHI_ONLY)
    rows = result["decisions"]
    for rule, row in rows.items():
        for ref, counts in references.items():
            _require(_json(row[f"goal_vs_{ref}"]) == _json(_goal(row["confusion"], counts)),
                     f"Incorrect {rule} goal vs {ref}")
    gate = result["transfer_strict_gate"]
    _row("earlier strict gate", gate, held)
    _require(all(rows["strict"]["confusion"][k] <= gate["confusion"][k] for k in ("tp", "fp")),
             "Strict calls exceed the transfer gate")
    goal = dict(deciding_rule="primary", **rows["primary"]["goal_vs_transfer"])
    target = dict(deciding_rule="strict", met=rows["strict"]["nonempty_zero_false_alarms"])
    _require(_json(result["goal"]) == _json(goal), "Incorrect joint goal")
    _require(_json(result["precision_target"]) == _json(target), "Incorrect precision target")


def _selection(training, evaluation):
    _require(not {"icbhi", "sprsound", "test"}.intersection(training), "Expected training-only report")
    for key in protocol.SHARED:
        _require(_json(training[key]) == _json(evaluation[key]), f"Reports differ on {key}")
    selection = training["validation"].copy()
    digest = selection.pop("selection_sha256")
    _require(hashlib.sha256(_json(selection).encode()).hexdigest() == digest, "Selection SHA-256 mismatch")
    overlap = [training["split"]["final_shared_patients"], *(evaluation[s]["patient_overlap"] for s in _FIELDS)]
    _require(_ints(*overlap) and not any(overlap), "Reports indicate patient overlap")
    _require("grouped" in selection["icbhi"] and selection["icbhi"].keys() == selection["sprsound"].keys(),
             "Training assignments differ")
    controls = [selection["phase"][k] for k in ("time_shift_max", "frequency_shift_max")]
    _require(all(type(x) in (int, float) and 0 <= x <= 1 for x in controls), "Invalid phase controls")
    peak = max(controls)
    phase = next((i / 10 for i in range(6, 11) if i / 10 > peak), None)
    _require(selection["cutoffs"]["phase"] == phase, "Phase cutoff disagrees with controls")
    _require(selection["primary_training_floors_observed"]["threshold"] == selection["cutoffs"]["primary"],
             "Primary threshold mismatch")
    return selection


def _held_out(source, result, selection):
    test, rows = result["test"], result["decisions"]
    held = _cohort(source, test)
    rank = result["ranking"]
    _require(all(re.fullmatch("[0-9a-f]{64}", digest) for digest in
                 (result["predictions_sha256"], rank["sha256_float64_le"]))
             and all(type(rank[k]) in (float, int) and 0 <= rank[k] <= 1
                     for k in ("average_precision", "roc_auc")), f"Invalid {source} score summary")
    _rules(source, source, rows, held, selection)
    if source == "icbhi":
        _goals(result, held)
        _bounds(result, _TRANSFER)
        _ranking_limits(result, _TRANSFER)
    support = []
    for rule, row in rows.items():
        if row is None:
            continue
        _assessment(f"{source} {rule}", row, test, source, result.get("previous"))
        if source == "sprsound":
            support.append(_groups(rule, row, row["by_event_type"], events=True))
        else:
            _require(set(row["by_crackle"]) <= {"absent", "present"}, "Unknown crackle status")
            support.append((_groups(rule, row, row["by_device"]),
                            _groups(rule, row, row["by_crackle"]),
                            _groups(rule, row, result["microphones"][rule], microphones=True)))
    _require(all(part == support[0] for part in support), f"{source} subgroup support differs by rule")


def verify(training, evaluation):
    """Raise ValueError if the two parsed confirmation reports cannot be reconciled."""
    try:
        selection = _selection(training, evaluation)
        for source in _FIELDS:
            cohort = _cohort(source, training[f"{source}_train"])
            for split, assignment in selection[source].items():
                _rules(f"{source} {split}", source, assignment["decisions"], cohort, selection)
                if source == "icbhi":
                    _row("calibration transfer", assignment["transfer_primary"], cohort)
                    _bounds(assignment, assignment["transfer_primary"]["confusion"])
            _nested(source, training["stress_test"], cohort)
            _held_out(source, evaluation[source], selection)
    except (KeyError, TypeError, AttributeError, IndexError, ArithmeticError) as exc:
        raise ValueError(f"Malformed confirmation report: {exc}") from exc


def _check_transfer(evaluation, transfer):
    """Check the earlier selection, thresholds, score vector and actual calls."""
    training = evaluation["validation"]
    previous = transfer["validation"]
    _require(training["transfer_selection_sha256"] == previous["selection_sha256"],
             "Transfer training selection changed")
    for key, old in (("transfer_primary", "primary"), ("transfer_high", "high_precision"),
                     ("transfer_strict", "strict")):
        cutoff = previous["cutoffs"][old]
        _require(training["cutoffs"][key] == (None if cutoff is None else cutoff["threshold"]),
                 f"Transfer cutoff changed for {old}")
    ic = evaluation["icbhi"]
    _require(ic["previous_ranking"]["sha256_float64_le"]
             == transfer["score_summary"]["transfer"]["sha256_float64_le"],
             "Transfer score fingerprint changed")
    _require(ic["test"] == transfer["test"] and evaluation["split"] == transfer["split"]
             and ic["previous"]["confusion"] == transfer["primary"]["confusion"] == _TRANSFER
             and ic["transfer_strict_gate"]["confusion"] == transfer["strict"]["confusion"],
             "Transfer benchmark comparison changed")


def _check_protocol_counts(report):
    """Check cohort sizes from the pinned tree and the fixed synthetic design."""
    for cohort, recordings, people in ((report["sprsound_train"], 1949, 251),
                                        (report["sprsound"]["test"], 355, 41)):
        _require(cohort["recordings"] == recordings and cohort["patients_with_events"] <= people,
                 "SPRSound recording or patient coverage differs from the selected file list")
    probe = report["synthetic_interference"]
    expected = [("clean", None)] + [(kind, db) for kind in ("breath", "fan", "voice", "drift")
                                    for db in (-6, 0)]
    observed = [(row["condition"], row["level_db"]) for row in probe["conditions"]]
    _require((probe["seed"], probe["sessions"], probe["cycles_per_session"]) == (21122026, 6, 5)
             and observed == expected, "Synthetic conditions differ from the plan")
    for row in probe["conditions"]:
        for site, size in (("single", 30), ("paired", 60)):
            calls = row[site]["calls"]
            _require(row[site]["inputs"] == size and set(calls) == {"transfer", *_RULES["icbhi"]}
                     and _ints(*calls.values()) and calls["transfer"] <= size
                     and calls["strict"] <= calls["confirmed"] <= calls["primary"] <= size,
                     "Inconsistent synthetic call counts")


def verify_files(directory, references, *, root=protocol.ROOT):
    """Recompute metrics and check exact replay of the plan and saved chart."""
    train, test = (json.loads((directory / name).read_bytes()) for name in
                   ("confirmation_stress.json", "confirmation.json"))
    verify(train, test)
    ic = test["icbhi"]
    expected = figure({
        "ICBHI ensemble": _ICBHI_ONLY,
        "Transfer": ic["previous"]["confusion"],
        "Timed model, primary": ic["decisions"]["primary"]["confusion"],
        "Confirmed": ic["decisions"]["confirmed"]["confusion"],
        "Strict": ic["decisions"]["strict"]["confusion"],
    })
    _require((directory / "confirmation.svg").read_bytes() == expected.encode(),
             "Figure does not match the counts")
    plan = (references / "confirmation_plan.json").read_bytes()
    receipt = json.loads((references / "sprsound_receipt.json").read_bytes())
    protocol.check(train, plan, receipt, test, root)
    _check_protocol_counts(test)
    _check_transfer(test, json.loads((references / "transfer.json").read_bytes()))
    original = references / "confirmation.json"
    if directory.resolve() != references.resolve() and original.is_file():
        saved = json.loads(original.read_bytes())
        for source in _FIELDS:
            _require(test[source]["predictions_sha256"] == saved[source]["predictions_sha256"],
                     f"{source} scores or decisions changed on replay")
    return test


def _line(name, row):
    if row is None:
        return f"{name:12} unavailable"
    c, m = row["confusion"], row["metrics"]
    p = "undefined" if m["precision"] is None else f'{m["precision"]:.2%}'
    return (f'{name:12} {c["tp"]:4} {c["fp"]:4} {c["fn"]:4} {c["tn"]:5}'
            f' {p:>10} {m["sensitivity"]:8.2%} {m["accuracy"]:9.2%} {row["patients_with_detections"]:7}')


def main():
    parser = argparse.ArgumentParser(prog="python -m examples.verify_confirmation", description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=Path("reports"),
                        help="Directory with both confirmation reports and the generated figure")
    args = parser.parse_args()
    try:
        test = verify_files(args.report_dir, protocol.ROOT / "reports")
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ArithmeticError) as exc:
        parser.exit(1, f"Cannot verify confirmation reports. {exc}\n")
    print("Plan, acquisition receipt, nested counts, decisions, transfer replay and figure agree.")
    for source, title in (("icbhi", "ICBHI cycles"), ("sprsound", "SPRSound events")):
        result = test[source]
        patients = result["test"]["patients_with_wheeze"]
        print(f"\n{title}   People counts those with a true detection out of {patients} with wheeze.")
        print("Rule           TP   FP   FN    TN  Precision   Recall  Accuracy  People")
        if source == "icbhi":
            print(_line("transfer", result["previous"]))
        for rule, row in result["decisions"].items():
            print(_line(rule, row))
    ic = test["icbhi"]
    strict = ic["decisions"]["strict"]
    status = "met" if ic["precision_target"]["met"] else "unmet"
    print(f'\nStrict 100% wheeze precision target {status} on this retrospective ICBHI sample.')
    print(f'{strict["confusion"]["tp"]} of {strict["calls"]} calls correct across '
          f'{strict["patients_with_calls"]} patients receiving calls. '
          f'Recall {strict["metrics"]["sensitivity"]:.2%}.')
    joint = "met" if ic["goal"]["all_three"] else "unmet"
    print(f"Primary joint goal {joint} (100% precision with higher accuracy and recall than transfer).")


if __name__ == "__main__":
    main()
