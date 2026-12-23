"""Patient-grouped model selection for a regularized linear wheeze classifier."""

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix_at_thresholds
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PENALTIES = (0.001, 0.01, 0.1, 1.0)


def patient_folds(y, patients, n_folds=5):
    """Greedily balance the two class counts, allocating whole patients at a time."""
    groups, membership = np.unique(patients, return_inverse=True)
    if len(groups) < n_folds or n_folds < 2:
        raise ValueError("Need at least one patient per fold and two folds")
    counts = np.zeros((len(groups), 2))
    np.add.at(counts, (membership, y), 1)
    if np.any(counts.sum(axis=0) == 0):
        raise ValueError("Training requires both classes")
    shares = counts / counts.sum(axis=0)
    # Largest relative contributors first. Ties follow sorted patient ID.
    load = np.zeros((n_folds, 2))
    assignments = np.empty(len(groups), dtype=int)
    for i in np.argsort(-shares.max(axis=1), kind="stable"):
        # Minimize the increase in total squared class load over all folds.
        fold = np.argmin(load @ shares[i])
        assignments[i] = fold
        load[fold] += shares[i]
    if (load == 0).any():
        raise ValueError("Too few patients of either class to populate all folds")
    return assignments[membership]


def duration_control(lengths, y, folds):
    """Check how informative cycle duration alone is under the same assignment."""
    duration = np.log(np.asarray(lengths, dtype=float))
    x = np.column_stack([duration, duration**2])
    scores = np.empty(len(y))
    for k in np.unique(folds):
        valid = folds == k
        estimator = make_pipeline(StandardScaler(), LogisticRegression())
        estimator.fit(x[~valid], y[~valid])
        scores[valid] = estimator.predict_proba(x[valid])[:, 1]
    return float(average_precision_score(y, scores))


def fit(x, y, penalty):
    """Fit the scaler and class-balanced logistic regression on these rows only."""
    # sklearn divides its L2 coefficient by n. Keep the penalty on the
    # mean loss constant when moving from a fold to the full training set.
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            alpha=penalty * len(y), class_weight="balanced", solver="lbfgs",
            tol=1e-9, max_iter=1000,
        ),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        return model.fit(x, y)


def f1_threshold(y, scores):
    """Choose the highest score cutoff among those maximizing validation F1."""
    _, fp, fn, tp, thresholds = confusion_matrix_at_thresholds(y, scores)
    # Divide once to preserve exact ties. Thresholds are in descending order.
    f1 = 2 * tp / (2 * tp + fp + fn)
    i = np.argmax(f1)
    return float(thresholds[i]), float(f1[i])


def select(x, y, patients, names):
    """Tune on pooled out-of-fold scores. Test examples are never passed here."""
    fold = patient_folds(y, patients)
    folds = [fold == k for k in np.unique(fold)]
    candidates = []
    best_ap = -1
    for feature_set, columns in (
        ("energy", np.array([name.startswith("energy_") for name in names])),
        ("all", np.ones(len(names), dtype=bool)),
    ):
        subset = x[:, columns]
        for penalty in PENALTIES:
            scores = np.empty(len(y))
            for val in folds:
                model = fit(subset[~val], y[~val], penalty)
                scores[val] = model.predict_proba(subset[val])[:, 1]
            ap = float(average_precision_score(y, scores))
            candidate = {"features": feature_set, "penalty": penalty, "average_precision": ap}
            candidates.append(candidate)
            if ap > best_ap:
                best_ap = ap
                chosen = columns
                best = candidate
                best_scores = scores

    threshold, f1 = f1_threshold(y, best_scores)
    validation = {
        "candidates": candidates,
        "selected": {**best, "threshold": threshold, "f1": f1},
        "validation_folds": [
            {
                "patients": len(np.unique(patients[v])),
                "cycles": int(v.sum()),
                "positive_cycles": int(y[v].sum()),
                "average_precision": float(average_precision_score(y[v], best_scores[v])),
            }
            for v in folds
        ],
    }
    return chosen, validation
