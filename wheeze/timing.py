"""Training targets for the four local heads of the acoustic event model."""

from dataclasses import dataclass

import numpy as np

from . import auxiliary, event_images
from .data import RATE
from .event_images import CELLS, Images

HEADS = ("wheeze", "crackle", "other_musical_sound", "breath")


@dataclass
class Targets:
    images: Images
    labels: np.ndarray
    dense: np.ndarray

    def take(self, rows):
        return Targets(self.images.take(rows), self.labels[rows], self.dense[rows])


def _unknown(n):
    return np.full((n, len(HEADS), CELLS), -1, dtype=np.float32)


def _occupancy(edges, indicators):
    """Fraction of the real samples inside each time cell that carry a tag."""
    if edges[0] != 0 or edges[-1] != len(indicators) or np.any(np.diff(edges) < 0):
        raise ValueError("Event indicators and spectrogram sample edges disagree")
    cumulative = np.zeros((len(indicators) + 1, indicators.shape[1]), dtype=np.float32)
    np.cumsum(indicators, axis=0, out=cumulative[1:])
    counts = np.diff(cumulative[edges], axis=0)
    return counts.T / np.maximum(np.diff(edges), 1)


def icbhi(cycles, annotations):
    """Retain every cycle flag, masking unreliable timing per class and file."""
    images = event_images.transform(cycles.signals, cycles.stems)
    dense = _unknown(len(cycles.y))
    if set(annotations) != set(cycles.stems):
        raise ValueError("Expected event annotations for exactly the training recordings")
    for i, stem in enumerate(cycles.stems):
        start = round(cycles.bounds[i, 0] * RATE)
        indicators = np.zeros((len(cycles.signals[i]), 2), dtype=np.uint8)
        for lo, hi, name in annotations[stem]:
            left = max(0, round(lo * RATE) - start)
            right = min(len(indicators), round(hi * RATE) - start)
            if right > left:
                indicators[left:right, int(name == "crackle")] = 1
        dense[i, :2] = _occupancy(images.edges[i], indicators)
    summary = {}
    for j, flags in enumerate((cycles.y, cycles.crackles)):
        disagree = (dense[:, j].max(axis=1) > 0) != flags
        disputed = np.unique(cycles.stems[disagree])
        rows = np.isin(cycles.stems, disputed)
        dense[rows, j] = -1
        summary[HEADS[j]] = {
            "disagreements": int(disagree.sum()),
            "recordings_without_timing": len(disputed),
            "cycles_without_timing": int(rows.sum()),
        }
    return Targets(images, cycles.y, dense), summary


def stethoscope(source):
    """Return fitting examples and a distinct set of reserved date windows.

    Include short ambiguous windows while estimating file background. Their
    audio never supplies a training example or a development decision.
    """
    intervals = list(auxiliary.intervals(source.development))
    step = auxiliary.FRAME_SAMPLES
    waves = [source.samples[i, lo * step:hi * step].astype(np.float32) / 32768
             for i, lo, hi in intervals]
    rec = np.array([i for i, _, _ in intervals])
    images = event_images.transform(waves, rec)
    del waves
    dense = _unknown(len(rec))
    counts = np.empty(len(rec), dtype=int)
    for i, (recording, lo, hi) in enumerate(intervals):
        ev = source.events[recording, lo:hi]
        counts[i] = ev[:, 3].sum()
        indicators = np.stack([
            ev[:, 3], ev[:, 4:].max(axis=1), ev[:, :2].max(axis=1)
        ], axis=1)
        dense[i, [0, 2, 3]] = _occupancy(images.edges[i], indicators.repeat(step, axis=0))
    labels = (counts >= auxiliary.MIN_WHEEZE_FRAMES).astype(int)
    valid = (counts == 0) | (labels == 1)
    held = source.development[rec]
    if np.intersect1d(source.dates[source.development], source.dates[~source.development]).size:
        raise ValueError("Overlapping auxiliary date groups")
    targets = Targets(images, labels, dense)
    return targets.take(valid & ~held), targets.take(valid & held)


def sprsound(source):
    """SPRSound training files provide event labels without within-event tags."""
    if source.split != "train" or source.held is None:
        raise ValueError("Only the SPRSound training partition can supply targets")
    if np.intersect1d(source.patients[source.held], source.patients[~source.held]).size:
        raise ValueError("Overlapping SPRSound training and development patients")
    images = event_images.transform(source.signals, source.rec)
    return Targets(images, source.y, _unknown(len(source.y)))
