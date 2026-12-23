"""Overlay another person's breathing, or spectrum-matched noise, on 4 kHz recordings."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import welch

from wheeze.data import RATE

GAIN_DB = -6.0  # Overlay RMS relative to the whole target recording.
SEGMENT = 1024  # Hann window for the Welch spectrum, 50% overlap.
SMOOTHING_BINS = 4.0


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def _recordings(cycles):
    """Slices of consecutive cycles per recording, rejecting splits and gaps."""
    stems = cycles.stems
    if not len(stems):
        raise ValueError("No cycles")
    edges = [0, *(np.flatnonzero(stems[1:] != stems[:-1]) + 1).tolist(), len(stems)]
    slices = [slice(a, b) for a, b in zip(edges[:-1], edges[1:])]
    if len(np.unique(stems)) != len(slices):
        raise ValueError("Cycles of one recording are not consecutive")
    samples = np.rint(np.asarray(cycles.bounds) * RATE)
    if (samples.shape != (len(stems), 2) or len(cycles.patients) != len(stems)
            or not np.array_equal(samples[:, 1] - samples[:, 0], [len(x) for x in cycles.signals])):
        raise ValueError("Sample lengths disagree with cycle boundaries")
    for part in slices:
        if np.unique(cycles.patients[part]).size != 1:
            raise ValueError("A recording must belong to one person")
        if np.any(samples[part][1:, 0] != samples[part][:-1, 1]):
            raise ValueError("Gap or overlap between cycles of one recording")
    return slices


def _donor_pool(donors):
    """Recordings by person, for people with no wheeze in any donor recording."""
    positive = set(donors.patients[donors.y == 1].tolist())
    pool = {}
    for part in _recordings(donors):
        person = int(donors.patients[part.start])
        if person not in positive:
            pool.setdefault(person, []).append(part)
    return pool


def _excerpt(sound, length, rng):
    """A uniformly placed run, or the full recording continued by reflection."""
    if len(sound) < length:
        return np.pad(sound, (0, length - len(sound)), mode="reflect"), True
    start = int(rng.integers(len(sound) - length + 1))
    return sound[start:start + length], False


def _shaped_noise(reference, rng):
    """Stationary Gaussian noise with the reference's smoothed power spectrum."""
    # The offset contributes to the level being matched.
    grid, power = welch(
        reference, fs=RATE, window="hann", nperseg=SEGMENT,
        noverlap=SEGMENT // 2, detrend=False,
    )
    # Undo one-sided doubling so smoothing sees the even, two-sided spectrum.
    power[1:-1] /= 2
    power = gaussian_filter1d(power, SMOOTHING_BINS, mode="mirror")
    count = len(reference)
    response = np.sqrt(np.interp(np.fft.rfftfreq(count, 1 / RATE), grid, power))
    return np.fft.irfft(np.fft.rfft(rng.standard_normal(count)) * response, n=count)


def mix(target, donors, *, seed, probability=1.0):
    """Return (real, placebo, summary), with waveforms in target cycle order.

    Each selected recording gets one overlay across all its cycles, at the same
    RMS in both versions. Target labels are never read. Unselected recordings
    share the input arrays.
    """
    if not 0 <= probability <= 1:
        raise ValueError("Probability must lie in [0, 1]")
    rng = np.random.default_rng(seed)
    if np.shape(donors.y) != donors.patients.shape or not np.isin(donors.y, [0, 1]).all():
        raise ValueError("Each donor cycle needs a binary annotation")
    parts, pool = _recordings(target), _donor_pool(donors)
    real, placebo = list(target.signals), list(target.signals)
    summary = {
        "recordings": len(parts), "mixed_recordings": 0,
        "mixed_cycles": 0, "reflected_recordings": 0,
    }
    for part in parts:
        if rng.random() >= probability:
            continue
        own = int(target.patients[part.start])
        people = sorted(person for person in pool if person != own)
        if not people:
            raise ValueError("No wheeze-free donor from a different patient")
        choices = pool[people[int(rng.integers(len(people)))]]
        source = choices[int(rng.integers(len(choices)))]

        waves = target.signals[part]
        sound = np.concatenate(waves)
        if len(sound) < SEGMENT:
            raise ValueError("Target recording is shorter than one spectrum window")
        excerpt, reflected = _excerpt(
            np.concatenate(donors.signals[source]), len(sound), rng
        )
        level = _rms(sound) * 10 ** (GAIN_DB / 20)
        if not 0 < level < np.inf or not 0 < _rms(excerpt) < np.inf:
            raise ValueError("Silent or non-finite recordings have no defined mixing level")
        noise = _shaped_noise(excerpt, rng)
        if not 0 < _rms(noise) < np.inf:
            raise ValueError("Cannot match the noise level on this excerpt")

        cuts = np.cumsum([len(wave) for wave in waves])[:-1]
        for output, overlay in ((real, excerpt), (placebo, noise)):
            mixed = sound + overlay * (level / _rms(overlay))
            output[part] = np.split(mixed, cuts)
        summary["mixed_recordings"] += 1
        summary["mixed_cycles"] += len(waves)
        summary["reflected_recordings"] += int(reflected)
    return real, placebo, summary
