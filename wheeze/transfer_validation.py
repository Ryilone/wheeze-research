"""Select one set of decision thresholds on the training patients only."""

import hashlib
import json

import numpy as np
from sklearn.metrics import average_precision_score

from . import calibration, detector, evidence, model, operating, validation
from .experiment import _score_summary
from .metrics import confusion, decision_metrics, microphone_summary


def _summarize(cycles, scores, cut):
    if cut is None:
        return None
    calls = scores >= cut["threshold"]
    counts = confusion(cycles.y, calls)
    return {
        "metrics": decision_metrics(counts),
        "confusion": counts,
        "patients_with_predictions": len(np.unique(cycles.patients[calls])),
        "patients_with_false_positives": len(np.unique(cycles.patients[calls & (cycles.y == 0)])),
    }


def _fold_results(cycles, folds, scores, cuts):
    rows = []
    for group in np.unique(folds):
        valid = folds == group
        y = cycles.y[valid]
        rows.append({
            "fold": int(group),
            "patients": len(np.unique(cycles.patients[valid])),
            "cycles": int(valid.sum()),
            "positive_cycles": int(y.sum()),
            "average_precision": float(average_precision_score(y, scores[valid])),
            "confusion": {
                name: confusion(y, scores[valid] >= cut["threshold"]) if cut else None
                for name, cut in cuts.items()
            },
        })
    return rows


def _strict_sensitivity(cycles, rows, upper=None):
    """Omit each patient from calibration on fixed, out-of-fold score vectors.

    This diagnostic does not refit the predictors. It cannot estimate the
    performance of a new fit or choose a different threshold for evaluation.
    """
    matrix = np.stack(list(rows.values()))
    limits = matrix if upper is None else np.stack([upper[key] for key in rows])
    calls = np.zeros(matrix.shape, dtype=bool)
    omitted = np.zeros(len(cycles.y), dtype=bool)
    thresholds = []
    unavailable = 0
    for patient in np.unique(cycles.patients):
        valid = cycles.patients == patient
        cut = operating.strict_across_splits(
            cycles.y[~valid], matrix[:, ~valid], conservative=True,
            negative_upper=limits[:, ~valid],
        )
        if cut is None:
            # Keep all omitted cycles and count any positives as missed.
            unavailable += 1
            omitted |= valid
            continue
        thresholds.append(cut["threshold"])
        calls[:, valid] = matrix[:, valid] >= cut["threshold"]
    return {
        "patients": len(np.unique(cycles.patients)),
        "omissions_without_cutoff": unavailable,
        "positive_cycles_without_cutoff": int(cycles.y[omitted].sum()),
        "threshold_range": [min(thresholds), max(thresholds)] if thresholds else None,
        "pooled_confusion": {
            key: confusion(cycles.y, pred) for key, pred in zip(rows, calls)
        },
    }


def _recording_check(y, rows, lower, upper, strict):
    """Report the cost of guarding against a missing peer at calibration time."""
    unguarded = operating.strict_across_splits(y, list(rows.values()), conservative=True)

    def limits(point):
        if point is None:
            return None
        t = point["threshold"]
        return {
            name: {
                "true_positives_retained_in_every_scenario": int(
                    np.sum((y == 1) & (lower[name] >= t))
                ),
                "negatives_flagged_in_any_scenario": int(np.sum((y == 0) & (upper[name] >= t))),
            } for name in rows
        }

    return {
        "strict_without_missing_recording_constraint": unguarded,
        "without_constraint": limits(unguarded),
        "with_constraint": limits(strict),
    }


def validate(inputs, cycles, quiet, supplement, device, *, components=None):
    """Cross-fit and select cutoffs. Optionally retain each training score vector."""
    n_folds = min(5, len(np.unique(cycles.patients)))
    folds = model.patient_folds(cycles.y, cycles.patients, n_folds)
    assignments = {"grouped": folds, **dict(validation._alternative_splits(cycles, n_folds))}
    assignments["tone"] = calibration.tone_folds(cycles.patients, inputs.periodic, n_folds)
    rows, lower, upper = {}, {}, {}
    controls = {"local": {}, "without_corroboration": {}}
    ap = {}
    for name, groups in assignments.items():
        print(f"Training assignment {name} ...", flush=True)
        parts = validation.cross_fit(inputs, cycles, groups, device, supplement=supplement)
        if components is not None:
            components[name] = groups, parts
        args = parts, cycles.stems, cycles.bounds, quiet
        local, bounded, rows[name] = evidence.stages(*args)
        lower[name], upper[name] = evidence.recording_bounds(*args, rows[name])
        controls["local"][name] = local
        controls["without_corroboration"][name] = bounded
        _, previous = detector.combine(parts, cycles.stems, cycles.bounds)
        if name == "grouped":
            previous_cut = operating.choose_cutoffs(cycles.y, previous, folds)["primary"]
            previous_summary = _score_summary(previous)
        ap[name] = {
            view: float(average_precision_score(cycles.y, values))
            for view, values in {**parts, "previous": previous, "local": local,
                                 "without_corroboration": bounded, "transfer": rows[name]}.items()
        }
        print(f"  Transfer average precision {ap[name]['transfer']:.4f}", flush=True)

    cuts = calibration.choose(cycles.y, rows, folds, patients=cycles.patients, strict_upper=upper)
    report = {
        "cutoffs": cuts,
        "previous_primary": previous_cut,
        "previous_grouped_scores": previous_summary,
        "calibration": {
            name: {
                "average_precision": ap[name],
                "scores": _score_summary(scores),
                "upper_scores": _score_summary(upper[name]),
                "operating_points": {
                    point: _summarize(cycles, scores, cut) for point, cut in cuts.items()
                },
            } for name, scores in rows.items()
        },
        "folds": _fold_results(cycles, folds, rows["grouped"], cuts),
    }
    if "device" not in assignments:
        report["skipped_assignments"] = {
            "device": "Excluding all users of a recorder left fewer than two training classes."
        }
    # Fingerprint all choices and score vectors before opening any test recording.
    payload = json.dumps(report, sort_keys=True, allow_nan=False, separators=(",", ":"))
    report["selection_sha256"] = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    report["strict_sensitivity_without_refitting"] = _strict_sensitivity(cycles, rows, upper)
    report["missing_recording_check"] = _recording_check(
        cycles.y, rows, lower, upper, cuts["strict"]
    )
    # Descriptive comparisons only. Use complete recordings for each control,
    # so their strict cutoffs match the unguarded comparison above.
    report["controls_on_complete_recordings"] = {
        name: calibration.choose(cycles.y, values, folds, patients=cycles.patients)
        for name, values in controls.items()
    }
    report["grouped_microphone_audit"] = microphone_summary(cycles, rows["grouped"], cuts)
    return report, folds, rows["grouped"]


def stress_test(inputs, cycles, quiet, supplement, device, folds, scores, points):
    """Refit inner models and reselect all thresholds without each outer fold."""
    def inner_fit(train):
        # Each background statistic uses one whole recording. Outer folds
        # exclude whole patients, so retaining these values cannot mix folds.
        return validate(inputs.take(train), cycles.take(train), quiet[train],
                        supplement, device)[0]

    result = validation.nested_decisions(cycles, folds, scores, points, inner_fit)
    result["folds_without_cutoff"] = {
        name: [item["held_out_fold"] for item in result["inner_selections"]
               if item["selection"][name] is None]
        for name in points
    }
    return result
