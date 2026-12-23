"""Choose and stress-test event cutoffs with whole children held out at both levels."""

from dataclasses import dataclass

import numpy as np

from wheeze import assessment, confirm_validation, model as folds
from wheeze import timing

from . import model, reference

RULES = ("primary", "strict")
INNER = (4, 5)
OUTER = 5


def fit_cutoffs(y, scores):
    """Fit on two out-of-fold score vectors per model, in the same event order."""
    cuts = {}
    for name in model.MODELS:
        rows = {n: scores[n][name] for n in INNER}
        cuts[name] = confirm_validation.event_thresholds(y, rows)

    # Reserve room for score changes after refitting. Estimate variation where
    # either assignment scores an event highly, away from the easy negatives.
    a, b = (np.asarray(scores[n]["challenger"], dtype=float) for n in INNER)
    highest = float(max(a[y == 0].max(), b[y == 0].max()))
    high = np.maximum(a, b) >= 0
    margin = float(np.quantile(np.abs(a[high] - b[high]), .75)) if high.any() else None
    strict = None
    if margin is not None:
        floor = max(highest + margin, np.nextafter(highest, np.inf), cuts["challenger"]["primary"])
        if all((v[y == 1] >= floor).any() for v in (a, b)):
            strict = float(floor)
    cuts["challenger"]["strict"] = strict
    return cuts, {"maximum_negative": highest, "margin": margin, "events_for_margin": int(high.sum())}


def decisions(scores, cuts):
    """If a fold has no strict cutoff, none of its events receive a positive call."""
    calls = {}
    for name in model.MODELS:
        values = np.asarray(scores[name], dtype=float)
        if values.ndim != 1 or not np.isfinite(values).all():
            raise ValueError("Expected finite event scores")
        calls[name] = {}
        for rule in RULES:
            cut = cuts[name][rule]
            if cut is None and rule == "strict":
                mask = np.zeros(len(values), dtype=bool)
            elif cut is not None and np.isfinite(cut):
                mask = values >= cut
            else:
                raise ValueError("Invalid or unavailable event threshold")
            calls[name][rule] = mask
    return calls


@dataclass(repr=False)
class Study:
    supplement: reference.Supplement
    targets: timing.Targets
    features: model.Features
    categories: np.ndarray
    patients: np.ndarray
    device: str

    @classmethod
    def prepare(cls, directory, device):
        extra, source, targets = reference.prepare(directory, device)
        images = model.Features.build(source.signals, targets.images)
        return cls(extra, targets, images, model.categories(source.kind), source.patients, device)

    @property
    def y(self):
        return self.targets.labels

    def fit(self, train):
        return model.Detector.fit(self.supplement, self.targets, self.features,
                                  self.categories, train, self.device)

    def holdout(self, train, valid):
        _check_split(self.patients, train, valid)
        scores = self.fit(train).predict(self.features.take(valid))
        if any(scores[name].shape != (valid.sum(),) for name in model.MODELS):
            raise ValueError("Expected one score per held-out event")
        return scores


def _check_split(patients, train, valid):
    if (any(mask.shape != patients.shape or mask.dtype.kind != "b" or not mask.any()
            for mask in (train, valid)) or np.intersect1d(patients[train], patients[valid]).size):
        raise ValueError("Expected two nonempty groups with no shared patients")


def _groups(study, pool, count):
    """Build fold membership from just the allowed subset, in original row order."""
    assignment = folds.patient_folds(study.y[pool], study.patients[pool], count)
    for i in range(count):
        valid = np.zeros_like(pool)
        valid[pool] = assignment == i
        train = pool & ~valid
        _check_split(study.patients, train, valid)
        yield train, valid


def _cross_fit(study, pool, count):
    values = {key: np.full(len(study.y), np.nan) for key in model.MODELS}
    for i, (train, valid) in enumerate(_groups(study, pool, count), 1):
        print(f"  Calibration fit {i}/{count}", flush=True)
        scores = study.holdout(train, valid)
        for name in model.MODELS:
            values[name][valid] = scores[name]
    return {key: z[pool] for key, z in values.items()}


def _summary(y, patients, scores, calls):
    return {
        key: {
            "prediction_sha256": assessment.prediction_digest(scores[key], calls[key]),
            "ranking": assessment.ranking(y, scores[key]),
            "decisions": {rule: assessment.summarize(y, calls[key][rule], patients)
                          for rule in RULES},
        }
        for key in model.MODELS
    }


def _counts(y, patients):
    return {"events": len(y), "wheezes": int(y.sum()), "children": len(np.unique(patients)),
            "children_with_wheeze": len(np.unique(patients[y == 1]))}


def validate(study):
    """Evaluate the calibration procedure, then choose cutoffs for a full-data fit."""
    y, people = study.y, study.patients
    all_rows = np.ones(len(y), dtype=bool)
    outer = {name: np.full(len(y), np.nan) for name in model.MODELS}
    calls = {name: {rule: np.zeros(len(y), dtype=bool) for rule in RULES}
             for name in model.MODELS}
    records = []
    seen = np.zeros(len(y), dtype=bool)
    for i, (pool, valid) in enumerate(_groups(study, all_rows, OUTER), 1):
        print(f"Outer patient group {i}/{OUTER}", flush=True)
        inner = {n: _cross_fit(study, pool, n) for n in INNER}
        cuts, guard = fit_cutoffs(y[pool], inner)
        print("  Scoring the held-out group", flush=True)
        values = study.holdout(pool, valid)
        masks = decisions(values, cuts)
        if seen[valid].any():
            raise ValueError("Repeated outer patient group")
        seen[valid] = True
        for name in model.MODELS:
            outer[name][valid] = values[name]
            for rule in RULES:
                calls[name][rule][valid] = masks[name][rule]
        record = {
            "fit": _counts(y[pool], people[pool]), "held": _counts(y[valid], people[valid]),
            "cutoffs": cuts, "guard": guard,
            "held_results": _summary(y[valid], people[valid], values, masks),
        }
        records.append(record)
        summary = record["held_results"]["challenger"]["decisions"]
        print("  Held-out counts", {k: v["confusion"] for k, v in summary.items()}, flush=True)
    if not seen.all():
        raise ValueError("Missing outer predictions")

    # Reuse the outer scores exactly once as the five-fold calibration assignment.
    # No outer calls or outcomes were used in fitting that group's inner cutoffs.
    print("Final calibration on all training children", flush=True)
    results = {n: outer if n == OUTER else _cross_fit(study, all_rows, n) for n in INNER}
    cuts, guard = fit_cutoffs(y, results)
    return {
        "training": _counts(y, people),
        "outer_folds": records,
        "nested": _summary(y, people, outer, calls),
        "calibration": {
            str(n): _summary(y, people, z, decisions(z, cuts)) for n, z in results.items()
        },
        "calibration_cutoffs": cuts, "guard": guard,
    }, calls
