"""Patient bootstrap for SPRSound wheeze events, stratified by release year."""

import numpy as np

from wheeze.assessment import _intervals, _patient_counts, _samples, _validate
from wheeze.metrics import difference


def _totals(table, strata, repeats, seed):
    """Sum whole-patient rows per draw. Only one draw's patients are held at a time."""
    rng = np.random.default_rng(seed)
    totals = np.zeros((repeats, table.shape[1]), dtype=np.int64)
    for members in strata:
        for total in totals:
            draw = rng.integers(len(members), size=len(members))
            total += table[members[draw]].sum(axis=0)
    return totals


def _at_boundary(y, calls):
    """A bootstrap cannot invent a false (or true) call that never occurred."""
    return not (calls & (y == 0)).any() or not (calls & (y == 1)).any()


def bootstrap(y, calls, patients, years, *, reference=None, repeats=10000, seed=42):
    """Resample whole patients within each year, keeping each year's patient count.

    Metrics pool the events of all years. The result has the same fields as
    wheeze.assessment.bootstrap, and a reference is compared on the same draws.
    """
    _validate(y, calls, patients)
    if reference is not None:
        _validate(y, reference, patients)
    if np.shape(years) != y.shape:
        raise ValueError("Expected one release year per row")
    if repeats < 1:
        raise ValueError("Expected at least one bootstrap draw")
    _, first, membership = np.unique(patients, return_index=True, return_inverse=True)
    patient_years = years[first]
    if (patient_years[membership] != years).any():
        raise ValueError("Each patient must belong to exactly one release year")

    # Both models share a row per patient, so every draw is paired.
    table = np.hstack([_patient_counts(y, mask, membership)
                       for mask in (calls, reference) if mask is not None])
    strata = [np.flatnonzero(patient_years == year) for year in np.unique(patient_years)]
    totals = _totals(table, strata, repeats, seed)
    totals = totals[(totals[:, :2].sum(1) > 0) & (totals[:, 2:4].sum(1) > 0)]
    if not len(totals):
        raise ValueError("No resamples had both classes")

    samples = _samples(totals[:, :4])
    intervals = _intervals(samples)
    boundary = _at_boundary(y, calls)
    if boundary:
        intervals["precision"] = None
    result = {
        "seed": seed, "draws": repeats, "draws_with_both_classes": len(samples),
        "draws_with_precision": sum(m["precision"] is not None for m in samples),
        "percentile_95": intervals,
        "precision_interval_suppressed_at_boundary": boundary,
    }
    if reference is not None:
        changes = [difference(a, b) for a, b in zip(samples, _samples(totals[:, 4:]))]
        result["paired_change_95"] = _intervals(changes)
        result["draws_with_both_precisions"] = sum(m["precision"] is not None for m in changes)
        if boundary or _at_boundary(y, reference):
            result["paired_change_95"]["precision"] = None
    return result
