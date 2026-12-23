"""Measure lines that persist at a similar pitch in a single phone recording."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import ndimage, signal
from scipy.fft import rfft

from wheeze.data import RATE

WINDOW, HOP, FFT = 512, 80, 1024
FREQ = np.fft.rfftfreq(FFT, 1 / RATE)
BAND = (FREQ >= 100) & (FREQ <= 1600)
HIGHPASS = signal.butter(3, 80, btype="highpass", fs=RATE, output="sos")
NAMES = (
    "best", "second_episode", "coverage", "longest", "low", "middle", "high", "very_high",
    "fast_glide", "polyphony", "harmonicity", "harmonic_overlap", "undiscounted",
    "breath_contrast", "energy_fraction", "episodes_per_ten_seconds",
    "impulse_fraction", "low_bursts", "near_full_scale", "stationary_contrast",
)


def _power(samples):
    frames = sliding_window_view(samples, WINDOW)[::HOP]
    return np.abs(rfft(frames * np.hanning(WINDOW), FFT, workers=1)) ** 2


def _voice(contrast):
    """Look for three or more harmonics, a potential sign of speech or crying."""
    local = ndimage.maximum_filter1d(contrast, 3, axis=1)
    step = RATE / FFT
    base = np.arange(np.ceil(150 / step), np.floor(600 / step) + 1)
    # Intervening peaks reduce the evidence for a regular harmonic series.
    def peaks(offset):
        bins = np.rint(base[:, None] * (np.arange(1, 6) + offset)).astype(int)
        valid = bins * step <= 1850
        return ((local[:, np.where(valid, bins, 0)] >= 8) & valid).sum(axis=2)

    return np.max(np.clip((peaks(0) - 2) / 2, 0, 1) * (1 - peaks(.5) / 5), axis=1)


def _components(contrast, power):
    """Link narrow peaks across consecutive frames and close brief gaps."""
    local = ndimage.maximum_filter1d(contrast, 3, axis=1)
    peaks = (BAND & (contrast == local) & (contrast >= 10)
             & (power >= power[:, BAND].max() * 1e-5))
    # Contrast below the band was set to zero. At the first bin use
    # actual spectral power on both sides of the edge to reject a
    # descending shoulder from an out-of-band tone.
    first = np.flatnonzero(BAND)[0]
    peaks[:, first] &= power[:, first] >= power[:, first - 1]
    wide = ndimage.maximum_filter1d(peaks, 5, axis=1)
    filled = ndimage.binary_closing(np.pad(wide, ((2, 2), (0, 0))), np.ones((3, 1)))[2:-2]
    labels, _ = ndimage.label(filled, np.ones((3, 3)))
    for label, (times, bins) in enumerate(ndimage.find_objects(labels), 1):
        length = times.stop - times.start
        if length < 6:  # six occupied steps including closed gaps
            continue
        mask = peaks[times, bins] & (labels[times, bins] == label)
        high = np.where(mask, contrast[times, bins], 0)
        if high.max() < 14:
            continue
        present = high.max(axis=1) > 0
        t = np.arange(times.start, times.stop)[present]
        f = bins.start + high[present].argmax(axis=1)
        yield t, f, length * HOP / RATE


def features(samples):
    """Twenty summaries of one 4 kHz signal, scaled so full scale is ±1.

    Near-full-scale values are counted *after* resampling. This is not an
    estimate of the amount of clipping in the original recording.
    """
    x = np.asarray(samples, dtype=float)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected one nonempty, finite 4 kHz signal")
    clipping = np.mean(np.abs(x) >= .999)
    x = x - x.mean()
    if not np.any(x):
        return np.zeros(len(NAMES))
    if len(x) < WINDOW:
        x = np.pad(x, (0, WINDOW - len(x)))
    x /= np.max(np.abs(x))
    raw = _power(x)
    power = _power(signal.sosfiltfilt(HIGHPASS, x))
    db = 10 * np.log10(power + 1e-12)
    # Relative prominence in a 250 Hz neighborhood. Reduce persistent hum by
    # at most 6 dB so a long tone can still be detected.
    # Reflect at the analysis boundary so suppressed low frequencies do
    # not exaggerate the contrast just above the high-pass cutoff.
    contrast = np.zeros_like(db)
    above = db[:, FREQ >= 100]
    contrast[:, FREQ >= 100] = above - ndimage.median_filter(above, (1, 65))
    stationary = np.clip(np.quantile(contrast, .2, axis=0), 0, 6)
    contrast -= stationary
    voice = _voice(contrast)
    strength = np.zeros((len(power), 6))
    activity = np.zeros_like(power, dtype=bool)
    episodes = []
    longest = undiscounted = 0.
    for t, f, duration in _components(contrast, power):
        quality = np.clip((np.median(contrast[t, f]) - 8) / 12, 0, 1)
        quality *= np.clip((duration - .08) / .22, 0, 1)
        score = quality * (1 - .7 * voice[t].mean())
        strength[t, 0] = np.maximum(strength[t, 0], score)
        band = 1 + np.searchsorted([250, 500, 1000], np.median(FREQ[f]))
        strength[t, band] = np.maximum(strength[t, band], score)
        if abs(FREQ[f[-1]] - FREQ[f[0]]) > 200 * duration:
            strength[t, 5] = np.maximum(strength[t, 5], score)
        activity[t, f] = True
        episodes.append((score, t[0], t[-1]))
        longest = max(longest, min(duration, 1.))
        undiscounted = max(undiscounted, quality)
    best, start, stop = max(episodes, default=(0., 0, 0))
    second = max((s for s, a, b in episodes if a - stop >= 20 or start - b >= 20), default=0.)
    # Compare to the lowest observed line. Two upper harmonics (e.g.
    # 2f and 3f) need not be integer multiples of one another.
    multiple = np.zeros(len(power), dtype=bool)
    for i in np.flatnonzero(activity.sum(axis=1) > 1):
        freq = FREQ[activity[i]]
        ratios = freq[1:] / freq[0]
        multiple[i] = np.any((ratios > 1.1) & (abs(ratios - np.rint(ratios)) > .1))
    marked = ndimage.maximum_filter1d(activity, 5, axis=1)
    share = power[marked & BAND].sum() / max(power[:, BAND].sum(), 1e-12)
    envelope_band = (FREQ >= 150) & (FREQ < 800)
    energy = np.median(db[:, envelope_band], axis=1)
    high = energy > np.median(energy)
    track = strength[:, 0]
    excess = (track[high].mean() - track[~high].mean()) if high.any() else 0.
    burst = raw[:, FREQ < 100].sum(axis=1)
    low_bursts = np.mean(burst > 10 * np.maximum(np.median(burst), 1e-12))
    impulses = np.mean(energy - ndimage.median_filter(energy, 11) > 8)
    return np.array([
        best, second, track.mean(), longest, *strength[:, 1:].mean(axis=0), multiple.mean(),
        voice.mean(), np.mean(voice * track), undiscounted, excess, share,
        len(episodes) * RATE * 10 / len(x), impulses, low_bursts, clipping, stationary[BAND].max(),
    ])
