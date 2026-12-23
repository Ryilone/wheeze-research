"""Cross-fit the timed detector with entire patients held out in both labeled cohorts."""

from dataclasses import dataclass

import numpy as np

from . import temporal
from .event_images import CELLS
from .model import patient_folds
from .timing import HEADS, Targets
from .validation import _train_rows


@dataclass
class Cohort:
    targets: Targets
    patients: np.ndarray

    def __post_init__(self):
        if self.patients.shape != self.targets.labels.shape:
            raise ValueError("Expected one patient per labeled segment")

    @property
    def y(self):
        return self.targets.labels

    def folds(self, count):
        return patient_folds(self.targets.labels, self.patients, count)

    def prepare(self, device, *, exclude=None):
        rows = self.targets
        if exclude is not None:
            train = _train_rows(self.patients, exclude)
            if not train.any() or not exclude.any():
                raise ValueError("Empty patient partition")
            rows = rows.take(train)
        return temporal.Training.prepare(rows, device)

    def empty_frames(self):
        return np.full((len(self.patients), len(HEADS), CELLS), np.nan, dtype=np.float32)


def cross_fit(icbhi, stethoscope, sprsound, folds, device, *, seed=230):
    """Assign disjoint SPRSound patients to the same number of model fits.

    A recorder holdout in ICBHI can affect only some rows of a patient.
    In that case all their other recordings are still excluded from fitting.
    """
    if np.shape(folds) != icbhi.patients.shape:
        raise ValueError("Expected one validation group per ICBHI cycle")
    keys = np.unique(folds)
    external = sprsound.folds(len(keys))
    first, second = icbhi.empty_frames(), sprsound.empty_frames()
    for index, key in enumerate(keys):
        valid, held = folds == key, external == index
        print(f"  Event model {index + 1}/{len(keys)} ...", flush=True)
        snapshots = temporal.fit(
            icbhi.prepare(device, exclude=valid), stethoscope,
            sprsound.prepare(device, exclude=held), seed=seed,
        )
        for cohort, mask, output in ((icbhi, valid, first), (sprsound, held, second)):
            output[mask] = temporal.predict(snapshots, cohort.targets.images.pixels[mask])
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError("Incomplete out-of-fold event predictions")
    return first, second
