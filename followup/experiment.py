"""Make a training-only record first. An optional replay uses its fixed decisions."""

import numpy as np

from wheeze import assessment, confirm, confirmation, goal
from wheeze.data import read_cycles
from wheeze.metrics import confusion
from . import acoustics, development, nested, rules, selection, training
from .record import eligible, sources


def train(study, info, directory, device, *, screen_only=False, expected=development.REFERENCE):
    """No test recordings or labels are needed for either training stage."""
    record = {"sources_sha256": sources(), "training": info, "provenance": confirm._provenance(device)}
    record["screen"] = development.run(study, directory, device, expected)
    print("Completed training screen.", flush=True)
    if not screen_only:
        record["nested"] = nested.run(study, device, record["screen"])
        eligible(record)
    if sources() != record["sources_sha256"]:
        raise ValueError("Study sources changed while training")
    return record


def check_record(record, info, device):
    if (record["sources_sha256"] != sources() or record["training"] != info
            or record["provenance"] != confirm._provenance(device)):
        raise ValueError("Training inputs, code or environment changed")
    if "nested" not in record:
        raise ValueError("A screen alone cannot authorize evaluation")
    screen = record["screen"]
    if (selection.pick_detection(screen["detection"]) != "crossdomain"
            or screen["detection_finalist"] != "crossdomain"
            or selection.pick_precision(screen["precision"], screen["stress"])
            != screen["precision_finalist"]):
        raise ValueError("Nomination disagrees with the training screen")
    permitted = eligible(record)
    if not any(permitted.values()):
        raise ValueError("Neither candidate passed both partitions. No test evaluation.")
    return permitted


def _test_calls(row, choices, permit):
    calls = {}
    if permit["detection"]:
        calls["detection"] = rules.rescue_score(row, choices["base"], choices["detection"]) >= 0
    if permit["precision"]:
        calls["precision"] = rules.strict(row, choices["precision_family"], choices["precision"])
    return calls


def evaluate(study, info, device, record, digest, archive, test_stems):
    """One retrospective comparison for each eligible family on the original patients."""
    permit = check_record(record, info, device)
    screen = record["screen"]
    family = screen["precision_finalist"]
    x = study.cycles
    ridges = np.array([acoustics.ridge(s) for s in x.signals]) if family == "ridge" else None
    fit = training.cross_fit(study, device, ridge_values=ridges)
    choices = rules.fit(list(fit.views.values()), fit.cuts, x.y, x.patients, family)
    if fit.digest != screen["base_selection_sha256"] or choices != screen["settings"]:
        raise ValueError("The training replay did not reproduce the locked calibration")

    models = [study.refit(device)]
    check_record(record, info, device)
    test = read_cycles(archive, test_stems)
    confirm._check_disjoint(x.patients, test.patients)
    row = training.score(test.signals, test.stems, test.bounds, models, fit.correction,
                         ridge=permit["precision"] and family == "ridge")
    base = choices["base"]
    reference = rules.above(row.scores.transfer, base["transfer_primary"])
    original = confirmation.decisions(row.scores, base)
    # No other submissions, alternative settings or ablations are run on these patients.
    calls = _test_calls(row, choices, permit)
    comparator = confusion(test.y, reference)
    results = {}
    for key, mask in calls.items():
        outcome = assessment.assess(test, mask, reference=reference)
        outcome["goal_vs_transfer"] = goal.check(outcome["confusion"], comparator)
        outcome["goal_vs_frozen_transfer"] = goal.check(outcome["confusion"], confirm.TRANSFER_PRIMARY)
        results[key] = outcome
    return {
        "training_sha256": digest, "test": test.describe(), "patient_overlap": 0,
        "transfer": comparator,
        "base_predictions_sha256": assessment.prediction_digest(row.scores.primary, original),
        "predictions_sha256": assessment.prediction_digest(row.scores.primary, calls),
        "decisions": results,
    }
