"""New evidence in the training challenge. All inputs are label-free."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import fft
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.special import expit, logsumexp

from wheeze import confirmation, phase
from wheeze.context import grouping
from wheeze.data import RATE


@dataclass
class Evidence:
    """Cycle scores. No identity, equipment, labels or cohort statistics."""

    scores: confirmation.Scores
    same_time: np.ndarray
    conservative: np.ndarray
    ridge: np.ndarray | None = None
    recurrence: np.ndarray | None = None


def agreement(fitted, external, valid):
    """Pool the soft minimum of two networks within the same real time cells."""
    if (fitted.shape != external.shape or valid.shape != fitted.shape
            or valid.dtype != bool or not valid.any(axis=1).all()):
        raise ValueError("Need matching acoustic scores and at least one real cell per cycle")
    a = fitted.astype(float)
    b = np.where(np.isfinite(external), external.astype(float), -50.0)
    both = np.where(valid, -np.logaddexp(-a, -b), -np.inf)
    return logsumexp(both, axis=1) - np.log(valid.sum(axis=1))


def measure(scores, predictions, external, valid, *, ridge=None, recurrence=None):
    same_time = agreement(predictions.frames[:, 0], external[:, 0], valid)
    weakest = np.minimum.reduce([
        predictions.parts[key] for key in ("periodicity", "contrast", "compressed")
    ])
    conservative = (scores.primary + weakest) / 2
    for values in (scores.primary, scores.transfer, same_time, conservative, ridge, recurrence):
        if values is not None and (values.shape != (len(valid),) or not np.isfinite(values).all()):
            raise ValueError("Missing or non-finite cycle evidence")
    return Evidence(scores, same_time, conservative, ridge, recurrence)


# A 128 ms Hann window every 32 ms. Seven frames span 320 ms.
WINDOW, HOP, STEPS = 512, 128, 7
LO, HI = 13, 154  # 102 to 1195 Hz, in bins of 4000 / 512 Hz
SLOPES = (-1000, -600, -300, -150, 0, 150, 300, 600, 1000)
_TIME = (np.arange(WINDOW) - WINDOW / 2) / RATE
_KERNELS = (np.hanning(WINDOW) * np.exp(
    -1j * np.pi * np.asarray(SLOPES)[:, None] * _TIME ** 2
)).astype(np.complex64)


def ridge(signal):
    """Strength of the best slowly varying pitch that rises above its own background."""
    x = np.asarray(signal, dtype=np.float32)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected a finite mono signal")
    if len(x) < WINDOW + (STEPS - 1) * HOP:
        return 0.0
    frames = sliding_window_view(x, WINDOW)[::HOP]
    frames = frames - frames.mean(axis=1, keepdims=True)
    purity = np.zeros((len(frames), HI - LO))
    for slope, kernel in zip(SLOPES, _KERNELS, strict=True):
        spectrum = fft(frames * kernel, axis=1, workers=1)[:, :HI + 12]
        power = (np.abs(spectrum) ** 2).astype(float)
        core = 3 * uniform_filter1d(power, 3, axis=1)
        band = 17 * uniform_filter1d(power, 17, axis=1)
        peaks = power == maximum_filter1d(power, 3, axis=1)
        ratio = core / np.maximum(band, 1e-20)
        purity = np.maximum(purity, (ratio * peaks)[:, LO:HI])
        if slope == 0:
            db = 10 * np.log10(core[:, LO:HI] + 1e-12)
    weights = purity * np.clip((db - np.quantile(db, 0.2, axis=0)) / 12, 0, 1)
    best = weights
    for i in range(1, STEPS):
        best = weights[i:] + maximum_filter1d(best[:-1], 5, axis=1, mode="constant")
    return float(best.max()) / STEPS


# Negative control from the selection round. Do pitches return in another breath
# at the same phase more often than after circular shifts of 1/4 to 3/4 of a cycle?
PHASES = 24
_BANDS = np.floor(np.log2(np.arange(10, 97) / 10) * 6)
_STARTS = np.flatnonzero(np.r_[True, np.diff(_BANDS) > 0])


def pitch_map(signal):
    site = phase._salience(phase._spectrum(signal))[2]
    bands = np.maximum.reduceat(site, _STARTS, axis=1)
    centers = (np.arange(len(site)) * phase.HOP + phase.WINDOW / 2) / max(len(signal), phase.WINDOW)
    cells = np.minimum((centers * PHASES).astype(int), PHASES - 1)
    out = np.zeros((PHASES, len(_STARTS)), dtype=np.float32)
    np.maximum.at(out, cells, bands)
    return out


def recurrence(maps, frames, valid, stems, bounds):
    """Within-session evidence from different breaths only. No peer gives zero."""
    times = (np.arange(PHASES) + 0.5) / PHASES
    weights = []
    for raw, mask in zip(frames[:, 0], valid, strict=True):
        z = raw[mask].astype(float)
        weights.append(expit(np.interp(times, (np.arange(len(z)) + 0.5) / len(z), z)))
    own = maps * np.asarray(weights)[:, :, None]
    other = np.zeros_like(own)
    sessions = defaultdict(lambda: defaultdict(list))
    for i, (session, breath) in enumerate(zip(*grouping(stems, bounds), strict=True)):
        sessions[session][breath].append(i)
    for breaths in sessions.values():
        if len(breaths) == 1:
            continue
        rows = sorted(row for indices in breaths.values() for row in indices)
        total = own[rows].sum(axis=0)
        for indices in breaths.values():
            other[indices] = (total - own[indices].sum(axis=0)) / (len(rows) - len(indices))
    peer = maximum_filter1d(other, 3, axis=1, mode="wrap")
    peer = maximum_filter1d(peer, 3, axis=2, mode="constant")

    def match(shift):
        overlap = (own * np.roll(peer, -shift, axis=1)).max(axis=2)
        return np.sqrt(np.sort(overlap, axis=1)[:, -3:].mean(axis=1))

    return match(0) - np.mean([match(i) for i in range(6, 19)], axis=0)
