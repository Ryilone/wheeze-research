"""Rebuild the original five fits, exposing additional intermediate acoustic scores."""

from dataclasses import dataclass

import numpy as np

from wheeze import (
    background, confirmation, confirm_stress, confirm_validation, detector, event_images,
    evidence, phase, temporal, time_validation, transfer_validation,
)
from . import acoustics

ASSIGNMENTS = ("grouped", "device", "shuffled_42", "shuffled_617", "tone")


@dataclass
class Calibration:
    views: dict[str, acoustics.Evidence]
    cuts: dict
    grouped: confirmation.Predictions
    folds: np.ndarray
    correction: confirmation.Calibration
    digest: str


def cross_fit(study, device, *, screen=False, ridge_values=None):
    """Train only on the supplied patients, including the background correction.

    Mirrors confirm_validation.cross_fit, retaining the time logits of both
    networks for the additional coincidence score. The original training
    fingerprint provides an independent check on the published base fits.
    """
    x = study.cycles
    components = {}
    transfer, folds, _ = transfer_validation.validate(
        study.features, x, study.quiet, study.supplement, device, components=components,
    )
    if tuple(components) != ASSIGNMENTS:
        raise ValueError("This comparison requires all five training assignments")
    external = study.sprsound
    keep = study.reference_rows
    if np.intersect1d(external.patients[keep], external.patients[~keep]).size:
        raise ValueError("The acoustic reference needs whole SPRSound training patients")
    print("Training the external acoustic reference ...", flush=True)
    snapshots = temporal.fit_external(
        study.stethoscope, temporal.Training.prepare(external.targets.take(keep), device),
    )
    images = study.icbhi.targets.images
    anchor = temporal.predict(snapshots, images.pixels)
    acoustic = background.features(
        study.features.periodic, study.support.harmonic, temporal.scores(anchor, images.valid),
    )
    local, _, _ = evidence.stages(components["grouped"][1], x.stems, x.bounds, study.quiet)
    reference = background.Reference.fit(local, acoustic)
    correction = confirmation.Calibration(snapshots, reference)
    maps = np.stack([acoustics.pitch_map(s) for s in x.signals]) if screen else None
    views, scores, events = {}, {}, {}
    for name, (groups, parts) in components.items():
        print(f"Validating timed detector on {name} assignment ...", flush=True)
        frames, aux = time_validation.cross_fit(
            study.icbhi, study.stethoscope, external, groups, device,
        )
        raw = confirmation.Predictions(parts, frames)
        if name == "grouped":
            grouped = raw
        scores[name] = confirmation.combine(
            raw, study.quiet, images.valid, study.support.by_cell,
            x.stems, x.bounds, reference, acoustic,
        )
        events[name] = confirmation.event_scores(aux, external.targets.images.valid)
        recurrence = (acoustics.recurrence(maps, frames, images.valid, x.stems, x.bounds)
                      if screen else None)
        views[name] = acoustics.measure(
            scores[name], raw, anchor, images.valid, ridge=ridge_values, recurrence=recurrence,
        )
    original = confirm_validation.select(
        x, external, folds, scores, events, transfer, study.support, study.controls, reference,
    )
    return Calibration(views, original["cutoffs"], grouped, folds, correction,
                       original["selection_sha256"])


def exclude(study, valid, external):
    """Construct the inner training set using complete patients from both sources."""
    for groups, mask in ((study.cycles.patients, valid), (study.sprsound.patients, external)):
        if (mask.dtype != bool or mask.shape != groups.shape or not mask.any() or mask.all()
                or np.intersect1d(groups[mask], groups[~mask]).size):
            raise ValueError("Missing or overlapping patients in a fold")
    return confirm_stress._take(study, ~valid, ~external)


def predict(models, features, pixels):
    previous, timed = models
    return confirmation.Predictions(previous.components(features), temporal.predict(timed, pixels))


def refit_grouped(study, device, fit):
    """Recover the exact grouped model for each altered development signal."""
    held = study.sprsound.folds(5)
    models = []
    for fold in range(5):
        valid = fit.folds == fold
        inner = exclude(study, valid, held == fold)
        nets = inner.refit(device)
        del inner
        raw = predict(nets, study.features.take(valid), study.icbhi.targets.images.pixels[valid])
        # No substitutes from earlier architectures, even for synthetic checks.
        if (not np.array_equal(raw.frames, fit.grouped.frames[valid])
                or any(not np.array_equal(z, fit.grouped.parts[key][valid])
                       for key, z in raw.parts.items())):
            raise ValueError("Refitting the grouped models changed the clean scores")
        models.append(nets)
    return models


def _predict_many(models, features, images, folds):
    """Score each cycle once out of fold, or average raw fits on external inputs."""
    if folds is None:
        if len(models) == 1:
            return predict(models[0], features, images.pixels)
        raw = [predict(nets, features, images.pixels) for nets in models]
        parts = {k: np.mean([r.parts[k] for r in raw], axis=0) for k in raw[0].parts}
        frames = np.mean([r.frames for r in raw], axis=0)
    else:
        if (folds.shape != (len(images.pixels),)
                or not np.array_equal(np.unique(folds), np.arange(len(models)))):
            raise ValueError("Expected a complete assignment to the grouped fits")
        parts = {}
        frames = np.full((len(folds), 4, event_images.CELLS), np.nan, dtype=np.float32)
        for k, nets in enumerate(models):
            valid = folds == k
            result = predict(nets, features.take(valid), images.pixels[valid])
            frames[valid] = result.frames
            for name, values in result.parts.items():
                parts.setdefault(name, np.full(len(folds), np.nan))[valid] = values
    return confirmation.Predictions(parts, frames)


def score(signals, stems, bounds, models, correction, *, folds=None, ridge=False):
    """Recompute all inputs. No labels or timing annotations enter prediction."""
    images = event_images.transform(signals, stems)
    support = phase.measure(signals, stems, bounds, edges=images.edges)
    features = detector.transform(signals)
    quiet = evidence.quiet_rates(signals, stems)
    raw = _predict_many(models, features, images, folds)
    anchor = temporal.predict(correction.snapshots, images.pixels)
    acoustics_ref = background.features(
        features.periodic, support.harmonic, temporal.scores(anchor, images.valid),
    )
    scores = confirmation.combine(
        raw, quiet, images.valid, support.by_cell, stems, bounds, correction.reference, acoustics_ref,
    )
    ridges = np.array([acoustics.ridge(s) for s in signals]) if ridge else None
    return acoustics.measure(scores, raw, anchor, images.valid, ridge=ridges)
