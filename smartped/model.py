"""Nested decisions for SMART-Ped. All training rows come from other children."""

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.special import logit
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from wheeze import periodicity
from wheeze.model import f1_threshold

TREES = 384
SCORES = ("baseline", "primary", "format")


@dataclass
class Inputs:
    """The format control is kept out of both acoustic models."""

    periodic: np.ndarray
    tracks: np.ndarray
    format: np.ndarray

    def take(self, rows):
        return Inputs(self.periodic[rows], self.tracks[rows], self.format[rows])


def predict(train, y, unseen):
    """Score complete files independently. Nothing is fitted to the new batch."""
    original = periodicity.fit(train.periodic, y)
    tr_scaler = StandardScaler().fit(train.tracks)

    def design(inputs):
        base = periodicity._interactions(original.scaler.transform(inputs.periodic.astype(float)))
        extra = np.clip(tr_scaler.transform(inputs.tracks), -4, 4)
        # Equal total scale for the two blocks before clipping, assuming unit variances.
        balance = np.sqrt(base.shape[1] / extra.shape[1])
        return base, np.column_stack((base, balance * extra))

    _, x = design(train)
    base, new = design(unseen)
    baseline = original.classifier.decision_function(base)
    linear = LogisticRegression(alpha=len(y) * y.mean() * (1 - y.mean()) / 4,
                                tol=1e-8, max_iter=500).fit(x, y)
    forest = ExtraTreesClassifier(n_estimators=TREES, max_features="sqrt", min_samples_leaf=3,
                                  random_state=42, n_jobs=1)
    forest.fit(np.column_stack((train.periodic, train.tracks)), y)
    p = forest.predict_proba(np.column_stack((unseen.periodic, unseen.tracks)))[:, 1]
    eps = 1 / (2 * TREES)
    primary = (linear.decision_function(new) + logit(np.clip(p, eps, 1 - eps))) / 2
    control = make_pipeline(StandardScaler(), LogisticRegression(alpha=1., max_iter=500))
    control.fit(train.format, y)
    return {"baseline": baseline, "primary": primary, "format": control.decision_function(unseen.format)}


def strict_margin(y, patient, scores):
    """Use the largest negative score per calibration child, never per test child."""
    negative = y == 0
    children, codes = np.unique(patient[negative], return_inverse=True)
    if len(children) < 4:
        return None
    peaks = np.full(len(children), -np.inf)
    np.maximum.at(peaks, codes, scores[negative])
    peaks.sort()
    return float(peaks[-1] + (peaks[-1] - peaks[-4]) / 2)


def decide(y, patient, fold, held, predictions):
    """One fit per calibration fold. Keep each score with its own fitted scale."""
    test = fold == held
    calibration = {k: np.full(len(y), np.nan) for k in ("baseline", "primary")}
    outer = {k: [] for k in SCORES}
    agree = np.ones(int(test.sum()), dtype=bool)
    margins = []
    for k, result in sorted(predictions.items()):
        valid = fold == k
        if k == held or not valid.any() or set(result) != set(SCORES):
            raise ValueError("Invalid split or missing score column")
        for name, values in result.items():
            if (values.shape != y.shape or not np.isfinite(values[test | valid]).all()
                    or not np.isnan(values[~(test | valid)]).all()):
                raise ValueError("Scores must be present only for calibration and evaluation")
            if name in calibration:
                calibration[name][valid] = values[valid]
            outer[name].append(values[test])
        margin = strict_margin(y[valid], patient[valid], result["primary"][valid])
        margins.append(margin)
        agree &= False if margin is None else result["primary"][test] > margin
    if len(margins) != 4 or not all(np.isfinite(v[~test]).all() for v in calibration.values()):
        raise ValueError("Incomplete calibration")
    cuts = {k: f1_threshold(y[~test], v[~test])[0] for k, v in calibration.items()}
    scores = {k: np.median(v, axis=0) for k, v in outer.items()}
    calls = {k: scores[k] >= limit for k, limit in cuts.items()}
    calls["strict"] = calls["primary"] & agree
    return scores, calls, {**cuts, "strict_margins": margins}


def crossfit(x, y, patient, fold):
    """Every file receives one outer decision. Each unordered pair of excluded
    folds needs one fit, used in both directions with separate calibration.
    """
    if (y.ndim != 1 or y.dtype.kind not in "iu" or patient.shape != y.shape
            or fold.shape != y.shape or patient.dtype.kind not in "iu" or fold.dtype.kind not in "iu"):
        raise ValueError("Expected aligned integer labels, patients and folds")
    for block, width in ((x.periodic, 54), (x.tracks, 20), (x.format, 3)):
        if block.shape != (len(y), width) or not np.isfinite(block).all():
            raise ValueError("Incomplete or nonfinite recording features")
    keys = np.unique(fold)
    if len(keys) != 5 or any(set(y[fold == k]) != {0, 1} for k in keys):
        raise ValueError("Need the five published folds with both classes")
    _, first, group = np.unique(patient, return_index=True, return_inverse=True)
    if not np.array_equal(fold[first][group], fold):
        raise ValueError("A child occurs in more than one fold")

    predictions = {k: {} for k in keys}
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            excluded = (fold == a) | (fold == b)
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                raw = predict(x.take(~excluded), y[~excluded], x.take(excluded))
            masked = {name: np.full(len(y), np.nan) for name in SCORES}
            for name in SCORES:
                masked[name][excluded] = raw[name]
            predictions[a][b] = predictions[b][a] = masked

    scores = {name: np.full(len(y), np.nan) for name in SCORES}
    calls = {name: np.zeros(len(y), bool) for name in ("baseline", "primary", "strict")}
    settings = []
    for k in keys:
        s, c, cuts = decide(y, patient, fold, k, predictions[k])
        for field in scores:
            scores[field][fold == k] = s[field]
        for field in calls:
            calls[field][fold == k] = c[field]
        settings.append(cuts)
    return scores, calls, settings
