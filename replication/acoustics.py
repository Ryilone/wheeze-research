"""Local pitch, spectral contrast and continuity in a single annotated event."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import rfft
from scipy.ndimage import uniform_filter, uniform_filter1d

from wheeze.data import RATE

WINDOW = RATE * 80 // 1000
HOP = RATE * 10 // 1000
TAPER = np.hanning(WINDOW).astype(np.float32)
BINS, STEPS = 64, 96
HZ = np.arange(4, BINS + 4) * RATE / WINDOW
SCALE = 24


def view(signal):
    """Represent the full event at 96 relative times, regardless of its duration."""
    x = np.asarray(signal)
    if (x.ndim != 1 or not x.size or x.dtype.kind not in "iuf"
            or not np.isfinite(x).all() or x.min() < -1e6 or x.max() > 1e6):
        raise ValueError("Expected a finite nonempty event waveform in audio range")
    x = x.astype(np.float32, copy=False)
    # A float32 mean can leave a small residual on an entirely flat signal.
    # Normalizing that residual would turn a DC offset into a strong ridge.
    padded = np.pad(x - np.float32(x.mean(dtype=np.float64)), WINDOW // 2, mode="reflect")
    frames = sliding_window_view(padded, WINDOW)[::HOP]
    # Keep a frequency margin while computing the moving averages.
    z = rfft(frames * TAPER, workers=1)[:, 4:4 + BINS + 8]
    z /= max(float(np.abs(z).max()), 1e-9)
    amp = np.abs(z)
    db = 20 * np.log10(amp + 1e-6)
    contrast = db - uniform_filter1d(db, 13, axis=1)
    local_power = uniform_filter1d(amp ** 2, 11, axis=1)
    peak = amp / np.sqrt(np.maximum(local_power, 0) + 1e-12)

    # A sustained pitch rotates neighboring Fourier coefficients together.
    ext = np.pad(z, ((1, 1), (0, 0)), mode="reflect")
    cross = uniform_filter(ext[2:] * ext[:-2].conj(), (3, 3))
    # Smooth the lagged powers with the same boundary treatment as the cross term.
    left = uniform_filter(np.abs(ext[:-2]) ** 2, (3, 3))
    right = uniform_filter(np.abs(ext[2:]) ** 2, (3, 3))
    coherence = np.abs(cross) / np.sqrt(np.maximum(left * right, 0) + 1e-18)
    rise = db - np.quantile(db, 0.2, axis=0)
    pixels = np.stack([(db + 27) / 12, contrast / 7, (coherence.clip(0, 1) - .55) * 2.5,
                       (peak - .7) * 1.5, (rise - 5) / 12])[:, :, :BINS]
    time = np.linspace(0, len(db) - 1, STEPS)
    index = time.astype(int)
    frac = (time - index)[:, None]
    scaled = pixels[:, index] * (1 - frac) + pixels[:, np.minimum(index + 1, len(db) - 1)] * frac
    return np.rint(scaled.transpose(0, 2, 1).clip(-5, 5) * SCALE).astype(np.int8)


def _profiles(pixels):
    db, contrast, coherence, peak = pixels[:, :4].astype(float).transpose(1, 0, 2, 3) / SCALE
    db = db * 12 - 27
    power = 10 ** (db / 10)
    energy = power.sum(1)
    share = power / (energy[:, None] + 1e-10)
    relative = 10 * np.log10(np.maximum(1e-8, share))
    coherence = coherence / 2.5 + .55
    peak = peak / 1.5 + .7
    contrast *= 7
    prominence = (contrast + .3 * relative) * coherence
    values = [-(share * relative).sum(1), np.log(energy.clip(min=1e-6)),
              (share * HZ[:, None]).sum(1), power.max(1)]
    for lo, hi in ((0, 150), (150, 250), (250, 400), (400, 625), (625, 850),
                   (150, 850), (250, 850), (0, 850)):
        band = (HZ >= lo) & (HZ < hi)
        values.extend([
            np.log(share[:, band].sum(1) + 1e-8), db[:, band].max(1),
            prominence[:, band].max(1), (.5 * relative[:, band] + contrast[:, band]).max(1),
            (peak[:, band] * coherence[:, band]).max(1),
        ])
    tracks = (share.argmax(1), prominence.argmax(1))
    values.extend(tracks)
    values.extend(np.abs(np.diff(t, axis=1, prepend=t[:, :1])) for t in tracks)
    grid = np.stack(values, axis=2)
    return np.hstack([grid.mean(1), grid.std(1), np.abs(np.diff(grid, axis=1)).mean(1),
                      *np.quantile(grid, [.15, .50, .85], axis=1)])


def profiles(pixels):
    """Reduce 48 spectral measurements to 288 descriptors, in bounded batches."""
    pixels = np.asarray(pixels)
    if (pixels.ndim != 4 or pixels.shape[1:] != (5, BINS, STEPS)
            or pixels.dtype != np.int8 or not len(pixels)):
        raise ValueError("Expected quantized event images")
    return np.vstack([_profiles(pixels[i:i + 96]) for i in range(0, len(pixels), 96)])
