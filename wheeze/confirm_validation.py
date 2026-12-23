"""Select the new cycle and event rules on training patients only."""

import hashlib
import json

import numpy as np

from . import assessment, background, calibration, confirmation, evidence, ordering, temporal, time_validation
from .experiment import _score_summary
from .phase import STABLE_PHASE


def fingerprint(values):
    raw = json.dumps(values, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def event_thresholds(y, rows):
    """Maximize the worst F1, or require no false calls on every assignment."""
    y = np.asarray(y)
    matrix = np.asarray(list(rows.values()), dtype=float)
    if (matrix.ndim != 2 or matrix.shape[1:] != y.shape or not np.isfinite(matrix).all()
            or not np.array_equal(np.unique(y), [0, 1])):
        raise ValueError("Expected complete SPRSound training scores and both classes")
    cuts = np.unique(matrix)[::-1]
    positives = int(y.sum())
    worst_tp = np.full(len(cuts), positives)
    worst_f1 = np.ones(len(cuts))
    no_errors = np.ones(len(cuts), dtype=bool)
    for scores in matrix:
        pos, neg = np.sort(scores[y == 1]), np.sort(scores[y == 0])
        tp = len(pos) - np.searchsorted(pos, cuts)
        fp = len(neg) - np.searchsorted(neg, cuts)
        worst_tp = np.minimum(worst_tp, tp)
        worst_f1 = np.minimum(worst_f1, 2 * tp / (positives + tp + fp))
        no_errors &= (tp > 0) & (fp == 0)
    strict = np.argmax(np.where(no_errors, worst_tp, -1))
    return {
        "primary": float(cuts[np.argmax(worst_f1)]),
        "strict": float(cuts[strict]) if no_errors.any() else None,
    }


def cycle_thresholds(cycles, folds, scores, transfer, controls):
    def cutoff(name):
        row = transfer["cutoffs"][name]
        return row["threshold"] if row is not None else None

    comparator = cutoff("primary")
    primary = None
    if comparator is not None:
        primary = calibration.choose(
            cycles.y, {key: row.primary for key, row in scores.items()}, folds,
            patients=cycles.patients,
            reference_calls={key: row.transfer >= comparator for key, row in scores.items()},
        )["primary"]

    return {
        "primary": primary["threshold"] if primary is not None else None,
        "phase": confirmation.phase_threshold(*controls),
        "transfer_primary": comparator,
        "transfer_high": cutoff("high_precision"),
        "transfer_strict": cutoff("strict"),
    }, primary


def _row(y, groups, calls):
    return {key: assessment.summarize(y, positives, groups) if positives is not None else None
            for key, positives in calls.items()}


def event_calls(scores, cuts):
    return {name: scores >= threshold if threshold is not None else None
            for name, threshold in cuts.items()}


def select(cycles, spr, folds, scores, events, transfer, phase, controls, reference):
    """Freeze all choices. The two sources never share targets, cutoffs or counts."""
    if scores.keys() != events.keys() or "grouped" not in scores:
        raise ValueError("Expected the same training assignments for both sources")
    cutoffs, primary = cycle_thresholds(cycles, folds, scores, transfer, controls)
    event_cuts = event_thresholds(spr.y, events)
    report = {
        "transfer_selection_sha256": transfer["selection_sha256"],
        "criteria": {
            "primary_objective": "maximize the worst gain in detections or correct cycles vs transfer",
            "minimum_pooled_recall": 0.80,
            "minimum_pooled_accuracy": 0.78,
            "minimum_grouped_fold_recall": 0.60,
            "minimum_grouped_fold_accuracy": 0.75,
            "minimum_mean_patient_recall": 0.60,
            "minimum_event_logit": confirmation.MIN_LOGIT,
            "minimum_phase_support": confirmation.MIN_PHASE,
            "steady_phase_resultant": STABLE_PHASE,
        },
        "cutoffs": cutoffs,
        "background": {
            "coefficients": reference.coefficients.tolist(),
            "intercept": reference.intercept,
            "log_density_sha256": hashlib.sha256(reference.density.astype("<f8").tobytes()).hexdigest(),
        },
        "primary_training_floors_observed": primary,
        "sprsound_cutoffs": event_cuts,
        "phase": {
            "harmonic": _score_summary(phase.harmonic),
            "simultaneous": _score_summary(phase.simultaneous),
            "time_shift_max": float(controls[0].strength().max()),
            "frequency_shift_max": float(controls[1].strength().max()),
        },
        "icbhi": {},
        "sprsound": {},
    }
    for key, row in scores.items():
        calls = confirmation.decisions(row, cutoffs)
        report["icbhi"][key] = {
            "ranking": assessment.ranking(cycles.y, row.primary),
            "event_scores": _score_summary(row.event),
            "agreement": _score_summary(row.agreement),
            "bounded_agreement": _score_summary(row.bounded),
            "decisions": _row(cycles.y, cycles.patients, calls),
        }
        if cutoffs["transfer_primary"] is not None:
            baseline = assessment.summarize(
                cycles.y, row.transfer >= cutoffs["transfer_primary"], cycles.patients,
            )
            report["icbhi"][key]["transfer_primary"] = baseline
            report["icbhi"][key]["descriptive_evidence_limits"] = ordering.evidence_limits(
                cycles.y, row.decision_inputs(), baseline["confusion"],
            )
        report["sprsound"][key] = {
            "ranking": assessment.ranking(spr.y, events[key]),
            "decisions": _row(spr.y, spr.patients, event_calls(events[key], event_cuts)),
        }
    report["selection_sha256"] = fingerprint(report)
    return report


def cross_fit(cycles, components, quiet, phase, training, device, periodic, reference_rows):
    """Train the ICBHI correction on grouped transfer scores, without test data.

    The second-stage fit sees the same training scores as the cutoffs. Nested
    validation must redo both stages before scoring each outer patient group.
    """
    first, hf, second = training
    if (reference_rows.shape != second.patients.shape or reference_rows.dtype.kind != "b"
            or np.intersect1d(second.patients[reference_rows], second.patients[~reference_rows]).size):
        raise ValueError("The acoustic reference requires whole SPRSound training patients")
    print("Fitting an independent acoustic reference for ICBHI ...", flush=True)
    subset = temporal.Training.prepare(second.targets.take(reference_rows), device)
    snapshots = temporal.fit_external(hf, subset)
    del subset
    images = first.targets.images
    acoustic = confirmation.reference_features(snapshots, images, periodic, phase.harmonic)
    local, _, _ = evidence.stages(components["grouped"][1], cycles.stems, cycles.bounds, quiet)
    reference = background.Reference.fit(local, acoustic)
    fit = confirmation.Calibration(snapshots, reference)
    scores, events = {}, {}
    for key, (folds, parts) in components.items():
        print(f"Validating timed detector on {key} assignment ...", flush=True)
        a, b = time_validation.cross_fit(first, hf, second, folds, device)
        raw = confirmation.Predictions(parts, a)
        if key == "grouped":
            grouped = raw
        scores[key] = confirmation.combine(raw, quiet, images.valid, phase.by_cell,
                                           cycles.stems, cycles.bounds, reference, acoustic)
        events[key] = confirmation.event_scores(b, second.targets.images.valid)
    return scores, events, grouped, fit
