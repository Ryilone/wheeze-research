"""Reselect all cutoffs excluding each outer group of training patients."""

import numpy as np

from . import assessment, confirmation, confirm_validation, time_validation


def _take(study, keep, external):
    """Subset complete patients. No precomputed feature crosses patients."""
    def restrict(cohort, mask):
        return time_validation.Cohort(cohort.targets.take(mask), cohort.patients[mask])

    return type(study)(
        study.cycles.take(keep), study.features.take(keep), study.quiet[keep], study.supplement,
        restrict(study.icbhi, keep), study.stethoscope, restrict(study.sprsound, external),
        study.support.take(keep), tuple(row.take(keep) for row in study.controls),
        study.reference_rows[external],
    )


def _aggregate(examples, decisions):
    return {name: assessment.summarize(examples.y, mask, examples.patients)
            for name, mask in decisions.items()}


def timing_check(y, decisions, frames, support, targets):
    """Audit the strongest confirming center after all outer decisions are fixed.

    Rotate the timing labels within the real cells of each cycle for a
    within-cycle comparison. Missing timing never counts as disagreement.
    """
    valid = targets.images.valid
    evidence = confirmation.supporting_centers(frames, valid, support)
    result = {}
    for name, strengths in zip(("confirmed", "strict"), evidence, strict=True):
        # Select one center per cycle from acoustic evidence alone. In a tie
        # choose the earliest center. The first and last cells cannot qualify.
        centers = strengths.argmax(axis=1) + 1
        hits = np.flatnonzero(decisions[name] & (y == 1))
        missing = overlap = full = shifted = edge_dependent = 0
        expected = 0.0
        for i in hits:
            center = centers[i]
            if strengths[i, center - 1] <= 0:
                raise ValueError("A confirmed call has no supporting center")
            real = np.flatnonzero(valid[i])
            if name == "strict":
                # A partially padded edge cell is valid if it contains real
                # samples. Flag centers that need either edge as a low flank.
                inner = real[1:-1]
                low = inner[frames[i, 0, inner] <= 0]
                if not (np.any(low < center) and np.any(low > center)):
                    edge_dependent += 1
            timing = targets.dense[i, 0, real]
            if np.any(timing < 0):
                missing += 1
                continue
            j = np.searchsorted(real, center)
            overlap += int(timing[j] > 0)
            full += int(timing[j] == 1)
            shifted += int(timing[(j - len(real) // 2) % len(real)] > 0)
            # Exact expectation over all circular shifts of this cycle.
            expected += np.count_nonzero(timing > 0) / len(real)
        result[name] = {
            "timing_unavailable": missing, "with_timing": len(hits) - missing,
            "center_overlaps": overlap, "center_fully_covered": full,
            "overlaps_after_half_cycle_shift": shifted,
            "expected_overlaps_uniform_cell": expected,
        }
        if name == "strict":
            result[name]["centers_needing_edge_flank"] = edge_dependent
    return result


def nested(study, device, folds, predictions, events):
    """The outer predictions and all inner choices exclude each evaluation patient.

    A rule without an eligible training threshold makes no calls on that fold.
    The fold still contributes its entire positive and negative support.
    """
    keys = np.unique(folds)
    external = study.sprsound.folds(len(keys))
    cycles = {k: np.zeros(len(folds), bool) for k in ("primary", "confirmed", "strict")}
    previous = np.zeros(len(folds), bool)
    segments = {k: np.zeros(len(external), bool) for k in ("primary", "strict")}
    results = []
    for index, key in enumerate(keys):
        print(f"Nested training check {index + 1}/{len(keys)} ...", flush=True)
        valid, held = folds == key, external == index
        for ids, mask in [(study.cycles.patients, valid), (study.sprsound.patients, held)]:
            if np.intersect1d(ids[mask], ids[~mask]).size:
                raise ValueError("Patient overlap between inner training and outer evaluation")
        inner = _take(study, ~valid, ~held)
        selection, _, _, _, correction = inner.validate(device)
        cuts = selection["cutoffs"]
        # Only the raw predictions were previously made without this fold.
        # The entire second stage, including the auxiliary fit, must be new.
        scores = correction.score(
            predictions.take(valid), study.quiet[valid], study.icbhi.targets.images.take(valid),
            study.support.take(valid), study.features.periodic[valid],
            study.cycles.stems[valid], study.cycles.bounds[valid],
        )
        new = confirmation.decisions(scores, cuts)
        if cuts["transfer_primary"] is not None:
            previous[valid] = scores.transfer >= cuts["transfer_primary"]
        for name, mask in new.items():
            cycles[name][valid] = mask
        event_cuts = selection["sprsound_cutoffs"]
        for name, calls in confirm_validation.event_calls(events, event_cuts).items():
            if calls is not None:
                segments[name][held] = calls[held]
        results.append({
            "outer_fold": int(key),
            "selection_sha256": selection["selection_sha256"],
            "cutoffs": cuts,
            "sprsound_cutoffs": event_cuts,
            "icbhi": {
                "patients": len(np.unique(study.cycles.patients[valid])),
                "cycles": int(valid.sum()), "positive_cycles": int(study.cycles.y[valid].sum()),
                "transfer_primary": assessment.summarize(
                    study.cycles.y[valid], previous[valid], study.cycles.patients[valid],
                ),
                "decisions": {
                    name: assessment.summarize(study.cycles.y[valid], mask[valid],
                                               study.cycles.patients[valid])
                    for name, mask in cycles.items()
                },
            },
            "sprsound": {
                "patients_with_events": len(np.unique(study.sprsound.patients[held])),
                "events": int(held.sum()), "positive_events": int(study.sprsound.y[held].sum()),
                "decisions": {
                    name: assessment.summarize(study.sprsound.y[held], mask[held],
                                               study.sprsound.patients[held])
                    for name, mask in segments.items()
                },
            },
        })
    return {
        "outer_folds": results,
        "transfer_primary": assessment.summarize(study.cycles.y, previous, study.cycles.patients),
        "primary_comparison": assessment.assess(study.cycles, cycles["primary"], reference=previous),
        "icbhi": _aggregate(study.cycles, cycles),
        "icbhi_timing": timing_check(
            study.cycles.y, cycles, predictions.frames, study.support.by_cell, study.icbhi.targets,
        ),
        "sprsound": _aggregate(study.sprsound, segments),
    }
