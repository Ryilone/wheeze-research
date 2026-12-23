"""Describe spectral shape and persistent narrow-band peaks in a breathing cycle."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from .data import RATE

WINDOW = RATE * 80 // 1000
HOP = RATE * 20 // 1000
TAPER = np.hanning(WINDOW)
FREQ = np.fft.rfftfreq(WINDOW, 1 / RATE)
PASSBAND = (FREQ >= 100) & (FREQ < 1600)
BANDS = ((100, 200), (200, 400), (400, 800), (800, 1600))


def matrix(signals):
    """Keep the same named columns in the quick baseline and ensemble comparisons."""
    rows = [features(x) for x in signals]
    names = list(rows[0])
    return np.asarray([[row[name] for name in names] for row in rows]), names


def features(samples: np.ndarray) -> dict[str, float]:
    """Return named features computed from this cycle only, independent of gain."""
    if samples.ndim != 1 or len(samples) < WINDOW or not np.isfinite(samples).all():
        raise ValueError("Expected at least 80 ms of finite mono audio")
    frames = sliding_window_view(samples, WINDOW)[::HOP]
    frames = frames - frames.mean(axis=1, keepdims=True)
    power = np.abs(np.fft.rfft(frames * TAPER)) ** 2
    power = power[:, PASSBAND]
    # Floor relative to this cycle so quiet bins and silent inputs stay finite.
    power = power / max(power.max(), 1e-30) + 1e-10
    db = 10 * np.log10(power)
    total = power.sum(axis=1)

    # A wheeze often forms a narrow ridge in the spectrogram. Compare each bin
    # to its 13-bin neighborhood, then downweight peaks near the noise floor.
    contrast = db - uniform_filter1d(db, size=13, axis=1)
    contrast = np.minimum(contrast, db - db.max(axis=1, keepdims=True) + 30)
    # Allow drift of one frequency bin (12.5 Hz) either way. Seven frames span
    # 200 ms from the start of the first window to the end of the last.
    nearby = maximum_filter1d(contrast, size=3, axis=1)
    ridge = uniform_filter1d(nearby, size=7, axis=0)[3:-3]

    result = {}
    for low, high in BANDS:
        band = (FREQ[PASSBAND] >= low) & (FREQ[PASSBAND] < high)
        energy = 10 * np.log10(power[:, band].sum(axis=1) / total)
        peak = contrast[:, band].max(axis=1)
        strength = (ridge if len(ridge) else nearby)[:, band].max(axis=1)
        for name, values in (("energy", energy), ("peak", peak), ("ridge", strength)):
            result[f"{name}_{low}_mean"] = float(values.mean())
            result[f"{name}_{low}_sd"] = float(values.std())
            result[f"{name}_{low}_p90"] = float(np.quantile(values, 0.9))
    return result
