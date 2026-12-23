"""Estimate recording-wide shifts of the transfer detector on an acoustic reference."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.special import softmax
from sklearn.linear_model import HuberRegressor

from .context import grouping
from .evidence import JOINT_SCALE, stages

GRID = np.arange(-9, 14.001, 0.25)
MAGNITUDE = np.array([0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6])
SHIFTS = np.r_[-MAGNITUDE, 0.0, MAGNITUDE]
TAIL = np.exp(-MAGNITUDE / 2)
TAIL /= TAIL.sum()
PRIOR = np.r_[0.15 * TAIL, 0.60, 0.25 * TAIL]


def features(periodic, harmonic, external):
    """Contrast across pitches, phase support and an independently trained score."""
    if (external.ndim != 1 or not external.size or periodic.shape != (len(external), 54)
            or harmonic.shape != external.shape or np.any((harmonic < 0) | (harmonic > 1))
            or not np.isfinite(harmonic).all()
            or not np.isfinite(external).all() or not np.isfinite(periodic).all()):
        raise ValueError("Expected aligned acoustic reference features")
    x = periodic.astype(float).reshape(-1, 3, 18).mean(axis=1)
    return np.column_stack([
        np.log1p(harmonic / 0.015), x[:, 7], x[:, 1] - x[:, 0], x[:, 3] - x[:, 0], external,
    ])


def _density(observed, expected):
    counts = np.histogram2d(observed, expected, bins=(GRID, GRID))[0]
    if counts.sum() == 0:
        raise ValueError("No training scores within the calibration grid")
    # A small, more widely smoothed component reduces sensitivity to empty cells.
    density = 0.95 * gaussian_filter(counts, 1.8) + 0.05 * gaussian_filter(counts, 5)
    return np.log(density / density.sum() + 1e-10)


def _estimate(log_likelihood, keys):
    # This pooled-data approximation treats up to five cycles as independent.
    # Long recordings and many channels cannot provide unbounded evidence.
    groups = {}
    index = np.array([groups.setdefault(key, len(groups)) for key in keys])
    sums = np.zeros((len(groups), len(SHIFTS)))
    np.add.at(sums, index, log_likelihood)
    weight = np.minimum(1, 5 / np.bincount(index))
    logits = sums * weight[:, None] + np.log(PRIOR)
    return (softmax(logits, axis=1) @ SHIFTS)[index]


@dataclass(frozen=True)
class Reference:
    coefficients: np.ndarray
    intercept: float
    density: np.ndarray

    @classmethod
    def fit(cls, local, acoustic):
        """Fit to the training patients' grouped out-of-fold acoustic scores."""
        if (acoustic.ndim != 2 or not acoustic.shape[1] or local.shape != (len(acoustic),)
                or not len(local) or not np.isfinite(local).all()
                or not np.isfinite(acoustic).all()):
            raise ValueError("Expected complete training scores and reference features")
        scale = np.maximum(acoustic.std(0), 1e-8)
        model = HuberRegressor(epsilon=1.5, alpha=0.1, max_iter=300, tol=1e-7)
        model.fit(acoustic / scale, local)
        coef = model.coef_ / scale
        intercept = float(model.intercept_)
        return cls(coef, intercept, _density(local, acoustic @ coef + intercept))

    def shift(self, local, acoustic, stems, bounds):
        if (not len(stems) or acoustic.shape != (len(stems), len(self.coefficients))
                or local.shape != (len(stems),) or not np.isfinite(local).all()
                or not np.isfinite(acoustic).all()):
            raise ValueError("Expected matching reference inputs and recording names")
        expected = acoustic @ self.coefficients + self.intercept
        corrected = local[:, None] - SHIFTS
        grid = np.stack([corrected, np.broadcast_to(expected[:, None], corrected.shape)])
        cells = (grid - GRID[0]) / 0.25 - 0.5
        likelihood = map_coordinates(self.density, cells, order=1, mode="nearest")
        sessions, _ = grouping(stems, bounds)
        return 0.65 * _estimate(likelihood, stems) + 0.35 * _estimate(likelihood, sessions)


def corrected(parts, quiet, stems, bounds, shift):
    """Remove a common shift on the four branches' shared score scale."""
    if np.shape(shift) != (len(stems),) or not np.isfinite(shift).all():
        raise ValueError("Expected one finite shift per cycle")
    adjusted = {
        key: scores - shift / (JOINT_SCALE if key == "joint" else 1)
        for key, scores in parts.items()
    }
    return stages(adjusted, stems, bounds, quiet)[1]
