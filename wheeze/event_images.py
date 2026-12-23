"""Recording-relative spectrograms and a sample map for local event supervision."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import rfft
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

from .data import RATE

WINDOW = RATE * 80 // 1000
HOP = RATE * 20 // 1000
STEPS = 192
STRIDE = 4
CELLS = STEPS // STRIDE
BINS = 80
CHANNELS = 6
SHAPE = (CHANNELS, BINS, STEPS)
SCALE = 24
TAPER = np.hanning(WINDOW).astype(np.float32)


@dataclass
class Images:
    """Input pixels and 49 sample edges delimiting the network's 48 time cells."""

    pixels: np.ndarray
    edges: np.ndarray

    @property
    def valid(self):
        return np.diff(self.edges, axis=1) > 0

    def take(self, rows):
        return Images(self.pixels[rows], self.edges[rows])


def _transform(wave):
    x = np.asarray(wave, dtype=np.float32)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected a finite, nonempty 4 kHz waveform")
    padded = np.pad(x - x.mean(), WINDOW // 2, mode="reflect")
    frames = sliding_window_view(padded, WINDOW)[::HOP]
    # Retain extra high frequencies while estimating local spectral averages.
    return rfft(frames * TAPER, workers=1)[:, 4:100]


def _pool(array):
    return uniform_filter1d(uniform_filter1d(array, 3, axis=1), 3, axis=0)


def _views(waves):
    """Use only segments from a single recording to estimate its background."""
    spectra = [_transform(x) for x in waves]
    amplitude = np.abs(np.concatenate(spectra))
    level = max(amplitude.max(), 1e-9)
    db = 20 * np.log10(amplitude / level + 1e-6)
    background = np.quantile(db, 0.20, axis=0).astype(np.float32)
    center = np.median(db, axis=0)
    shape = center - uniform_filter1d(center, 15)
    pitch = np.log2(np.arange(4, 100, dtype=np.float32) / 24)
    for spectrum in spectra:
        z = spectrum / level
        amp = np.abs(z)
        db = 20 * np.log10(amp + 1e-6)
        rise = db - background
        contrast = db - uniform_filter1d(db, 15, axis=1) - shape

        # A sustained tone rotates nearby bins together across short time lags.
        ext = np.pad(z, ((1, 1), (0, 0)), mode="reflect")
        rotation = ext[2:] * ext[:-2].conj()
        power = np.abs(ext) ** 2
        energy = _pool(power[2:]) * _pool(power[:-2])
        coherence = np.abs(_pool(rotation)) / np.sqrt(np.maximum(energy, 0) + 1e-22)
        strength = np.clip((rise - 3) / 13, 0, 1.6)
        envelope = amp / (1e-7 + gaussian_filter1d(amp, 12, axis=0)) ** 0.95
        peak = amp / np.sqrt(gaussian_filter1d(amp ** 2, 5, axis=1) + 1e-12)
        yield np.stack([
            (rise - 6) / 10,
            contrast / 6,
            (coherence.clip(0, 1) - 0.45) * strength * 3,
            2 * (np.sqrt(envelope) - 0.75),
            (peak - 0.55) * np.clip((rise + 5) / 13, 0.05, 1.25),
            np.broadcast_to(pitch, db.shape),
        ]).clip(-5, 5)


def _align(view, samples):
    """Center short inputs. Max-pool long ones without truncating either end."""
    n = view.shape[1]
    left = (STEPS - n) // 2
    if left >= 0:
        view = np.pad(view, ((0, 0), (left, STEPS - n - left), (0, 0)))
        indices = np.arange(STEPS + 1) - left
        end = left + n
    else:
        indices = np.linspace(0, n, STEPS + 1).astype(int)
        view = np.maximum.reduceat(view, indices[:-1], axis=1)
        end = STEPS
    edges = np.clip((indices - 0.5) * HOP, 0, samples).astype(np.int64)
    edges[end:] = samples
    # A fixed half-precision rounding step followed by signed-byte storage
    # keeps all three corpora in memory during grouped training.
    pixels = view[:, :, :BINS].transpose(0, 2, 1).astype(np.float16)
    pixels = np.rint(pixels.astype(np.float32) * SCALE).astype(np.int8)
    return pixels, edges[::STRIDE]


def transform(signals, names):
    """Compute inputs using no patient outcomes, labels or event times."""
    if not len(signals) or len(signals) != len(names):
        raise ValueError("Expected one recording name per waveform")
    groups = defaultdict(list)
    for i, name in enumerate(names):
        groups[name].append(i)
    pixels = np.empty((len(signals), *SHAPE), dtype=np.int8)
    edges = np.empty((len(signals), CELLS + 1), dtype=np.int64)
    for indices in groups.values():
        waves = [signals[i] for i in indices]
        for i, view in zip(indices, _views(waves), strict=True):
            pixels[i], edges[i] = _align(view, len(signals[i]))
    return Images(pixels, edges)
