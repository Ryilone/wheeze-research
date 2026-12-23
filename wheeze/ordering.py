"""Retrospective constraints on rules that never penalize stronger evidence."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow

from .goal import _counts


def _forced_calls(y, views):
    """For each true wheeze, find negatives that match or exceed all its scores."""
    y = np.asarray(y)
    if y.ndim != 1 or not np.array_equal(np.unique(y), [0, 1]) or not views:
        raise ValueError("Expected both classes and at least one score vector")
    # Compare one coordinate at a time. Stacking different dtypes could
    # round distinct integer scores into ties before the comparison.
    positive = y == 1
    forced = np.ones((np.count_nonzero(positive), np.count_nonzero(~positive)), bool)
    for values in views.values():
        z = np.asarray(values)
        if z.shape != y.shape or z.dtype.kind not in "biuf" or not np.isfinite(z).all():
            raise ValueError("Expected one finite score per view and cycle")
        forced &= z[~positive][None, :] >= z[positive][:, None]
    return forced


def bounds(y, views):
    """Count forced negatives per positive, as used in the original transfer audit."""
    forced = _forced_calls(y, views)
    n_pos, n_neg = forced.shape
    counts = forced.sum(axis=1)
    # At 99% precision, TP >= 99 * FP. Even detecting every positive cannot
    # permit more than floor(positives / 99) false alarms.
    limits = [int(np.count_nonzero(counts <= fp)) for fp in range(min(n_pos // 99, n_neg) + 1)]
    ceiling = max(n for fp, n in enumerate(limits) if n >= 99 * fp)
    return {
        "views": list(views),
        "positives": n_pos,
        "negatives": n_neg,
        "tp_upper_bound_by_fp_budget_from_zero": limits,
        "tp_upper_bound_at_zero_fp": limits[0],
        "tp_upper_bound_at_99_percent": ceiling,
    }


def _capacity(forced):
    """Upper bounds on TP for each FP budget. No classifier or cutoff is returned.

    Every edge joins a positive to a negative above it in all five scores.
    At least one endpoint must be misclassified. A flow assigning up to m
    units per positive and a per negative therefore satisfies
        flow <= m * FN + a * FP.
    Use the slopes of successive chords to obtain supporting lines for the
    whole trade-off. All capacities, bounds and comparisons use integers.
    """
    positives, negatives = forced.shape
    # A single detection that forces more than k alarms is impossible at k.
    limit = np.bincount(forced.sum(axis=1), minlength=negatives + 1).cumsum()
    pos, neg = np.nonzero(forced)
    if not len(pos):
        return limit

    source = positives + negatives
    sink = source + 1
    rows = np.r_[np.full(positives, source), pos, positives + np.arange(negatives)]
    cols = np.r_[np.arange(positives), positives + neg, np.full(negatives, sink)]
    budgets = np.arange(negatives + 1)
    # The endpoints are attainable. Take all free positives, or take every
    # positive and the union of its forced negatives.
    right = int(forced.any(axis=0).sum())
    pending = [(0, int(limit[0]), right, positives)]
    while pending:
        x0, y0, x1, y1 = pending.pop()
        m, a = x1 - x0, y1 - y0
        # A minimum cut cannot cross a forced edge. Removing its positive
        # from the source side would cost only m and save at least m + 1.
        costs = np.r_[np.full(positives, m), np.full(len(pos), m + 1), np.full(negatives, a)]
        graph = csr_matrix((costs, (rows, cols)), shape=(sink + 1, sink + 1))
        flow = maximum_flow(graph, source, sink)
        intercept = m * positives - int(flow.flow_value)
        limit = np.minimum(limit, (intercept + a * budgets) // m)
        if intercept == m * y0 - a * x0:
            continue  # The chord already bounds every point between its ends.

        # A minimum cut gives an intermediate (FP, TP) count above the chord.
        # Keep counts only. This retrospective check never changes predictions.
        residual = graph - flow.flow
        residual.eliminate_zeros()
        side = breadth_first_order(residual, source, directed=True, return_predecessors=False)
        tp = int((side < positives).sum())
        fp = len(side) - 1 - tp
        if not (x0 < fp < x1 and y0 < tp < y1 and m * tp - a * fp == intercept):
            raise ValueError("Inconsistent error bound from the flow calculation")
        pending.extend([(x0, y0, fp, tp), (fp, tp, x1, y1)])
    return limit


def evidence_limits(y, views, reference):
    """Bound the frozen decision inputs, without choosing any new rule or cutoff."""
    reference = _counts(reference)
    forced = _forced_calls(y, views)
    n_pos, n_neg = forced.shape
    if (n_pos != reference["tp"] + reference["fn"]
            or n_neg != reference["fp"] + reference["tn"]):
        raise ValueError("Reference and observations differ in class totals")
    limit = _capacity(forced)
    budget = np.arange(len(limit))
    higher_recall = limit > reference["tp"]
    higher_accuracy = limit + n_neg - budget > reference["tp"] + reference["tn"]
    eligible = higher_recall & higher_accuracy
    enough = np.flatnonzero(higher_recall)
    candidates = np.flatnonzero(eligible)
    precision = None
    if candidates.size:
        upper = limit[candidates]
        precision = float(np.max(upper / (upper + candidates)))
    return {
        "views": list(views),
        "tp_upper_bound_at_zero_fp": int(limit[0]),
        "tp_upper_bound_at_99_percent": int(limit[limit >= 99 * budget].max()),
        "tp_upper_bound_by_fp_budget_from_zero": limit[:n_pos // 99 + 1].tolist(),
        "minimum_total_errors_lower_bound": int((n_pos - limit + budget).min()),
        "minimum_fp_for_higher_recall_lower_bound": int(enough[0]) if enough.size else None,
        "precision_upper_bound_with_both_improvements": precision,
    }
