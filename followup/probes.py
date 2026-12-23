"""Perturb segmented cycles for sensitivity checks. Modified sounds have no ground truth."""

import hashlib

import numpy as np

from wheeze.data import RATE
from wheeze.interference import rms

SEED = 20261221
TRIM = RATE * 50 // 1000
GAINS = (0.5, 2)
NOISE_DB = -20
TONES_HZ = (150, 250, 400)
TONE_DB = (-20, -10)  # Relative to cycle RMS, for sensitivity checks only.


def _add(x, unit, db):
    return x + unit * (rms(x) * 10 ** (db / 20) / rms(unit))


def pink(x):
    """Full-band 1/f noise, seeded by the waveform so names and row order are irrelevant."""
    digest = hashlib.sha256(np.asarray(x, dtype="<f8").tobytes()).digest()
    rng = np.random.default_rng([SEED, int.from_bytes(digest[:8], "little")])
    spectrum = np.fft.rfft(rng.standard_normal(len(x)))
    spectrum[0] = 0
    spectrum[1:] /= np.sqrt(np.arange(1, len(spectrum)))
    return np.fft.irfft(spectrum, len(x))


def tone(hz, start, n):
    """One steady source on the recording clock, in phase at simultaneous microphones."""
    return np.sin(2 * np.pi * hz * (round(start * RATE) + np.arange(n)) / RATE)


def isolate(stems):
    """Give each cycle its own recording, session and breath. Keep patient and device."""
    rows = [stem.split("_") for stem in stems]
    return np.array([f"{patient}_{index}-{i}_{site}_{mode}_{device}"
                     for i, (patient, index, site, mode, device) in enumerate(rows)])


def cases(cycles):
    """Yield (name, signals, stems, bounds) for each condition, in the original row order.

    Supply complete sessions and recompute every feature from the yielded values.
    Labels only choose which cycles receive a tone and are never yielded. Since
    a tone then marks a negative, those conditions support false-positive counts only.
    Unchanged waveforms and trimmed views share memory with the input.
    """
    signals, stems, bounds, y = cycles.signals, cycles.stems, cycles.bounds, cycles.y
    if not len(signals) == len(stems) == len(bounds) == len(y) or not np.isin(y, (0, 1)).all():
        raise ValueError("Expected aligned cycles with binary labels")
    if any(x.ndim != 1 or len(x) <= 2 * TRIM or not np.isfinite(x).all() for x in signals):
        raise ValueError("Expected finite mono cycles longer than 100 ms")

    for gain in GAINS:
        yield f"gain_{gain}", [gain * x for x in signals], stems, bounds
    yield "pink_20db", [_add(x, pink(x), NOISE_DB) for x in signals], stems, bounds
    yield ("trim_50ms", [x[TRIM:-TRIM] for x in signals], stems,
           bounds + np.array([TRIM, -TRIM]) / RATE)
    for db in TONE_DB:
        for hz in TONES_HZ:
            changed = [x if label else _add(x, tone(hz, start, len(x)), db)
                       for x, label, start in zip(signals, y, bounds[:, 0], strict=True)]
            yield f"tone_{hz}hz_{-db}db", changed, stems, bounds
    yield "isolated", signals, isolate(stems), bounds
