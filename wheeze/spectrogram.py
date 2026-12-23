"""Gain-normalized spectrograms for expert-segmented breathing cycles."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

from .data import RATE

WINDOW = RATE * 80 // 1000
BINS = 96
RELATIVE_STEPS = 160
PADDED_STEPS = 224
TAPER = np.hanning(WINDOW).astype(np.float32)
LOW = 5  # 62.5 Hz at 4 kHz with a 320-point FFT


def magnitude(samples, hop):
    """Return the time-by-frequency magnitude matrix before gain normalization."""
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected one non-empty, finite 4 kHz mono waveform")
    frames = sliding_window_view(np.pad(x, WINDOW // 2, mode="reflect"), WINDOW)[::hop]
    spectrum = np.fft.rfft(frames * TAPER)
    return np.abs(spectrum[:, LOW:LOW + BINS])


def _magnitude(samples, hop):
    amp = magnitude(samples, hop)
    return amp / max(1e-9, amp.max())


def _resize(channels):
    """Linearly interpolate over the whole cycle, preserving the frequency grid."""
    t = np.linspace(0, channels.shape[1] - 1, RELATIVE_STEPS)
    left = t.astype(int)
    right = np.minimum(left + 1, channels.shape[1] - 1)
    w = (t - left).astype(np.float32)[None, :, None]
    result = (1 - w) * channels[:, left] + w * channels[:, right]
    return result.transpose(0, 2, 1)


def contrast(samples):
    """Highlight narrow peaks and suppress the cycle's average spectral color."""
    amp = _magnitude(samples, hop=80)
    db = 20 * np.log10(amp + 1e-6)
    smooth = uniform_filter1d(db, size=15, axis=1)
    channels = np.stack([(db - smooth.mean(axis=0)) / 10, (db - smooth) / 6])
    return _resize(channels.clip(-4, 5))


def compressed(samples):
    """Emphasize transient tones relative to their local background in time and pitch."""
    amp = _magnitude(samples, hop=60)
    db = 20 * np.log10(amp + 1e-6)
    local = db - uniform_filter1d(db, size=15, axis=1)
    residual = local - np.median(local, axis=0)
    # Per-channel energy normalization with a symmetric temporal smoother.
    envelope = gaussian_filter1d(amp, sigma=18, axis=0)
    normalized = amp / (1e-8 + envelope) ** 0.94
    power = amp**2
    concentration = power / (gaussian_filter1d(power, sigma=6, axis=1) + 1e-13)
    channels = np.stack([
        residual / 6,
        (np.sqrt(normalized) - 0.75) * 2,
        np.sqrt(concentration) - 0.5,
    ])
    # Preserve the physical 15 ms hop for short and typical cycles. For long
    # ones, pool neighboring frames by their maximum instead of cropping away
    # a possible wheeze. Only this view uses a fixed time scale before pooling.
    image = channels.transpose(0, 2, 1).clip(-5, 5)
    frames = image.shape[-1]
    if frames <= PADDED_STEPS:
        left = (PADDED_STEPS - frames) // 2
        image = np.pad(image, [(0, 0), (0, 0), (left, PADDED_STEPS - frames - left)])
    else:
        starts = np.linspace(0, frames, PADDED_STEPS, endpoint=False).astype(int)
        image = np.maximum.reduceat(image, starts, axis=-1)
    # Store compactly, then convert to float32 before fitting.
    return image.astype(np.float16)
