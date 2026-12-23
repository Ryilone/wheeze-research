"""Cycle decisions from a transfer detector, timed acoustic events and phase."""

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from . import background, evidence, temporal
from .context import session_scores

MIN_PHASE = 0.60
MIN_LOGIT = 2.0


@dataclass
class Predictions:
    """Uncalibrated detector outputs. Use only patient-disjoint fits for validation."""

    parts: dict[str, np.ndarray]
    frames: np.ndarray

    def take(self, rows):
        return Predictions({k: v[rows] for k, v in self.parts.items()}, self.frames[rows])


@dataclass
class Calibration:
    """A sound model trained outside ICBHI and a training-only shift estimate."""

    snapshots: list
    reference: background.Reference

    def score(self, predictions, quiet, images, support, periodic, stems, bounds):
        acoustic = reference_features(self.snapshots, images, periodic, support.harmonic)
        return combine(predictions, quiet, images.valid, support.by_cell, stems, bounds,
                       self.reference, acoustic)


def reference_features(snapshots, images, periodic, harmonic):
    frames = temporal.predict(snapshots, images.pixels)
    return background.features(periodic, harmonic, temporal.scores(frames, images.valid))


@dataclass
class Scores:
    transfer: np.ndarray
    primary: np.ndarray
    event: np.ndarray
    context: np.ndarray
    agreement: np.ndarray
    bounded: np.ndarray

    def decision_inputs(self):
        """All five inputs to the last decision step, for the ordering audit."""
        return {
            "primary": self.primary, "transfer": self.transfer, "context": self.context,
            "agreement": self.agreement, "bounded_agreement": self.bounded,
        }


def phase_threshold(time_control, frequency_control):
    """Use a tenth-step floor above the strongest shifted training control."""
    controls = np.stack([time_control.strength(), frequency_control.strength()])
    if (not controls.size or not np.isfinite(controls).all()
            or np.any((controls < 0) | (controls > 1))):
        raise ValueError("Expected valid phase controls")
    peak = controls.max()
    # An extreme control may be a persistent tone that survives shifting.
    # Mark confirmation unavailable if a strictly higher cutoff is impossible.
    # Compare the candidate directly. Multiplication by ten can round a
    # control just below a boundary up to the next integer.
    return next((i / 10 for i in range(11) if i / 10 >= MIN_PHASE and i / 10 > peak), None)


def supporting_centers(frames, valid, support):
    """Require a phase path centered inside three high-scoring time cells.

    The more restrictive check requires a low value somewhere before the
    run and another somewhere after it. Both cells must contain real samples.
    The convolutional receptive field can still extend into padding.
    Each output column j describes the center at time cell j + 1.
    """
    if (frames.ndim != 3 or frames.shape[1] != 4
            or frames.shape[::2] != valid.shape or valid.shape != np.shape(support)
            or not np.isfinite(frames).all() or not np.isfinite(support).all()
            or np.any((support < 0) | (support > 1))):
        raise ValueError("Expected aligned, finite time cells and phase support")
    wheeze, crackle, other, _ = frames.transpose(1, 0, 2)
    core = valid & (wheeze >= MIN_LOGIT) & (wheeze >= crackle) & (wheeze >= other)
    centers = core[:, :-2] & core[:, 1:-1] & core[:, 2:]
    values = np.where(centers, support[:, 1:-1], 0)
    low = valid & (wheeze <= 0)
    rises = np.logical_or.accumulate(low, axis=1)
    falls = np.logical_or.accumulate(low[:, ::-1], axis=1)[:, ::-1]
    bounded = np.where((rises & falls)[:, 1:-1], values, 0)
    return values, bounded


def aligned(frames, valid, support):
    """Return the strongest eligible path in each cycle for each rule."""
    values, bounded = supporting_centers(frames, valid, support)
    return values.max(axis=1, initial=0), bounded.max(axis=1, initial=0)


def combine(predictions, quiet, valid, support, stems, bounds, reference, acoustic):
    """All inputs are acoustic scores or recording geometry, without outcomes."""
    parts, frames = predictions.parts, predictions.frames
    local, _, transfer = evidence.stages(parts, stems, bounds, quiet)
    shift = reference.shift(local, acoustic, stems, bounds)
    adjusted = background.corrected(parts, quiet, stems, bounds, shift)
    event = temporal.scores(frames, valid)
    context = session_scores(event, stems, bounds)
    independent = session_scores(acoustic[:, -1], stems, bounds)
    # Only the weaker of the two event models can increase the score. Taper
    # that increase if even the background is pushing the transfer scores up.
    agreement_bonus = np.clip(1 + np.minimum(context, independent), 0, 2)
    primary = adjusted + agreement_bonus * np.clip(1 - shift, 0, 1)
    agreement, bounded = aligned(frames, valid, support)
    return Scores(transfer, primary, event, context, agreement, bounded)


def decisions(scores, cutoffs):
    """The strict calls are a subset of confirmed calls. All other rows are negative."""
    def passes(values, key):
        value = cutoffs[key]
        if value is None:
            # In a small training fold the requested cutoff may not exist.
            # Count every missed positive rather than dropping the fold.
            return np.zeros_like(values, dtype=bool)
        if not np.isfinite(value):
            raise ValueError("Expected a finite threshold")
        return values >= value

    high = passes(scores.transfer, "transfer_high")
    strict = passes(scores.transfer, "transfer_strict")
    primary = passes(scores.primary, "primary")
    supported = strict | (high & (scores.context >= MIN_LOGIT))
    return {
        "primary": primary,
        "confirmed": primary & supported & passes(scores.agreement, "phase"),
        "strict": primary & strict & passes(scores.bounded, "phase"),
    }


def event_scores(frames, valid):
    """Single-recording SPRSound event score with a competing-sound penalty."""
    wheeze, _, other, _ = frames.astype(float).transpose(1, 0, 2)
    if (wheeze.shape != valid.shape or not valid.any(axis=1).all()
            or not np.isfinite(frames).all()):
        raise ValueError("Expected finite event scores and a nonempty mask")
    rank = wheeze - np.logaddexp(0, other + 1)
    return logsumexp(np.where(valid, rank, -np.inf), axis=1) - np.log(valid.sum(axis=1))
