"""Look for the same oscillation at a second microphone or at twice its pitch."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import rfft
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.special import expit

from .context import grouping
from .data import RATE

WINDOW = RATE * 80 // 1000
HOP = RATE * 20 // 1000
TAPER = np.hanning(WINDOW).astype(np.float32)
BAND = slice(10, 97)  # 125 to 1,200 Hz in 12.5 Hz steps.
FUNDAMENTALS = np.arange(13, 55)  # 162.5 to 675 Hz. The second partial fits below Nyquist.
HARMONIC_FRAMES = 16
PAIRED_FRAMES = 8
STABLE_PHASE = 0.97


@dataclass(frozen=True)
class Confirmation:
    """Independent of the fitted detector. A missing second microphone scores zero."""

    harmonic: np.ndarray
    simultaneous: np.ndarray
    by_cell: np.ndarray | None = None

    def strength(self):
        return np.maximum(self.harmonic, self.simultaneous)

    def take(self, rows):
        cells = None if self.by_cell is None else self.by_cell[rows]
        return Confirmation(self.harmonic[rows], self.simultaneous[rows], cells)


def _spectrum(samples):
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected a finite nonempty 4 kHz waveform")
    if len(x) < WINDOW:
        x = np.pad(x, (0, WINDOW - len(x)))
    frames = sliding_window_view(x, WINDOW)[::HOP]
    spectrum = rfft((frames - frames.mean(axis=1, keepdims=True)) * TAPER, workers=1)
    return spectrum / max(np.abs(spectrum[:, BAND]).max(), 1e-10)


def _salience(spectrum):
    """Compare with eight flanking bins and each bin's own quieter moments."""
    power = np.abs(spectrum) ** 2
    # Accumulate in double precision to keep weak sidebands beside loud peaks.
    wide = 13 * uniform_filter1d(power.astype(float), 13, axis=1)
    core = 5 * uniform_filter1d(power.astype(float), 5, axis=1)
    background = np.maximum((wide - core) / 8, 0)
    floor = np.quantile(power, 0.2, axis=0)
    rise = 10 * np.log10((power + 1e-10) / (floor + 1e-10))
    contrast = 10 * np.log10((power + 1e-10) / (background + 1e-9))
    peaks = power == maximum_filter1d(power, 3, axis=1)
    sustained = expit((rise - 10) / 2)
    moving = ~_steady_bins(spectrum)
    overtone = np.minimum(expit((contrast - 8) / 2), sustained) * moving
    site = np.minimum(expit((contrast - 9) / 2), sustained) * peaks * moving
    return peaks, overtone, site[:, BAND]


def _track(weights, length):
    """Best mean per start time on paths that move at most one bin per hop."""
    if len(weights) < length:
        return np.empty(0)
    score = weights
    for step in range(1, length):
        best_previous = maximum_filter1d(score[:-1], 3, axis=1, mode="constant")
        score = weights[step:] + best_previous
    return score.max(axis=1) / length


def _smooth(values, frames=7):
    return uniform_filter1d(values, frames, axis=0, mode="constant")


def _unit(spectrum):
    return spectrum / (np.abs(spectrum) + 1e-8)


def _steady_bins(spectrum):
    """Mask nearly fixed pitches, including a bin on either side.

    Compare phases four hops apart so each pair uses disjoint Hann windows.
    Twelve phase advances span 16 frames (380 ms). A steady motor can produce
    a convincing octave at both microphones. A steady wheeze can be lost too.
    """
    mask = np.zeros(spectrum.shape, dtype=bool)
    if len(spectrum) < 16:
        return mask
    # The 0.97 threshold is on direction alone. A small denominator offset
    # can let a quiet, perfectly steady tone through. Silence contributes zero.
    # Compute in double precision even for subnormal single-precision bins.
    z = spectrum.astype(np.complex128, copy=False)
    magnitude = np.abs(z)
    unit = np.divide(z, magnitude, out=np.zeros_like(z), where=magnitude > 0)
    advances = unit[4:] * unit[:-4].conj()
    # Keep only complete 12-pair windows. Each result indexes a window start.
    stable = np.abs(_smooth(advances, 12)[6:-5]) >= STABLE_PHASE
    for offset in range(16):
        mask[offset:offset + len(stable)] |= stable
    return maximum_filter1d(mask, 3, axis=1)


def _harmonic(spectrum, peaks, salience, control):
    """Phase locking between a spectral peak and its second harmonic."""
    k = FUNDAMENTALS
    fundamental = _unit(spectrum[:, k]) ** 2
    weight = salience[:, k] * peaks[:, k]
    best = np.zeros_like(weight)
    # To break the timing match, shift only the second partial by half a cycle.
    if control is True:
        spectrum = np.roll(spectrum, len(spectrum) // 2, axis=0)
        salience = np.roll(salience, len(salience) // 2, axis=0)
    for delta in (-1, 0, 1):
        h = 2 * k + delta + (7 if control == "frequency" else 0)
        phase = fundamental * _unit(spectrum[:, h]).conj()
        lock = np.abs(_smooth(phase))
        evidence = weight * salience[:, h] * np.clip((lock - 0.5) / 0.45, 0, 1)
        best = np.maximum(best, evidence)
    return _track(best, HARMONIC_FRAMES)


def _coherence(x, y, frames):
    """Normalized cross-spectrum in a three-bin moving neighborhood."""
    def average(array):
        return _smooth(uniform_filter1d(array, 3, axis=1), frames)

    product = average(x * y.conj())
    energy = average(np.abs(x) ** 2) * average(np.abs(y) ** 2)
    return np.abs(product) / np.sqrt(np.maximum(energy, 1e-20))


def _match(first, second, control):
    x, a = first
    y, b = second
    if len(x) != len(y):
        raise ValueError("Paired microphones require matching frame counts")
    # A copied burst surrounded by silence can have median coherence zero.
    # Also screen for a common gain or polarity over the full active signal.
    # Only simultaneous evidence is affected, never the harmonic test.
    energy = np.sum(abs(x) ** 2, dtype=float) * np.sum(abs(y) ** 2, dtype=float)
    cross = np.abs(np.sum(x * y.conj(), dtype=np.complex128))
    if cross >= 0.9999 * np.sqrt(energy) or np.median(_coherence(x, y, 7)) >= 0.995:
        return np.empty(0)
    if control is True:
        y = np.roll(y, len(y) // 2, axis=0)
        b = np.roll(b, len(b) // 2, axis=0)
    elif control == "frequency":
        y = np.roll(y, 7, axis=1)
        b = np.roll(b, 7, axis=1)
    # One site must peak in the current bin. The other can peak one bin away.
    joint = maximum_filter1d(a, 3, axis=1) * maximum_filter1d(b, 3, axis=1)
    joint *= (a > 0) | (b > 0)
    strength = np.clip((_coherence(x, y, 15) - 0.4) / 0.5, 0, 1)
    return _track(joint * strength, PAIRED_FRAMES)


def measure(signals, stems, bounds, *, control=False, edges=None):
    """Get two label-free scores per cycle. No evidence crosses session boundaries.

    Only distinct microphones sharing the entire annotated interval can pair.
    For training controls, True shifts one input in time and "frequency"
    offsets it by seven bins. These checks cannot exclude shared artifacts.
    If sample edges are supplied, assign each path to its central time cell.
    """
    if control is not True and control is not False and control != "frequency":
        raise ValueError("Unexpected phase control")
    if not len(stems) or len(signals) != len(stems):
        raise ValueError("Expected one signal per recording interval")
    _, keys = grouping(stems, bounds)
    groups = defaultdict(list)
    for i, key in enumerate(keys):
        groups[key].append(i)
    harmonic = np.zeros(len(stems))
    simultaneous = np.zeros(len(stems))
    by_cell = None
    if edges is not None:
        edges = np.asarray(edges)
        if (edges.ndim != 2 or len(edges) != len(stems) or edges.shape[1] < 2
                or not np.isfinite(edges).all() or np.any(np.diff(edges) < 0)
                or np.any(edges[:, 0] != 0) or np.any(edges[:, -1] != list(map(len, signals)))):
            raise ValueError("Expected ordered cell edges spanning every waveform")
        by_cell = np.zeros((len(stems), edges.shape[1] - 1))

    def update(row, maxima, paths, length):
        maxima[row] = max(maxima[row], paths.max(initial=0))
        if by_cell is not None:
            centers = (np.arange(len(paths)) + (length - 1) / 2) * HOP + WINDOW / 2
            cells = np.searchsorted(edges[row], centers, side="right") - 1
            np.maximum.at(by_cell[row], cells, paths)

    for group in groups.values():
        others = {}
        for i in sorted(group, key=lambda j: stems[j]):
            z = _spectrum(signals[i])
            peaks, partial, site = _salience(z)
            update(i, harmonic, _harmonic(z, peaks, partial, control), HARMONIC_FRAMES)
            view = (z[:, BAND], site)
            for j, other in others.items():
                if stems[i] == stems[j]:
                    raise ValueError("Repeated recording in a simultaneous interval")
                paths = _match(view, other, control)
                update(i, simultaneous, paths, PAIRED_FRAMES)
                update(j, simultaneous, paths, PAIRED_FRAMES)
            others[i] = view
    return Confirmation(harmonic, simultaneous, by_cell)
