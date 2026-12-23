"""Two previously defined electronic-stethoscope simulations for development.

A single seed and recording ordinal control the draw, never label or identity.
Carry filter and compressor state across cycles of the same recording.
"""

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal
from scipy.fft import irfft, rfft
from scipy.ndimage import minimum_filter1d, uniform_filter1d

RATE = 4000
SEED = 472013
# Broad, rounded differences between train-only pooled median log spectra.
# This is an additional EQ on an already recorded signal, not a measured
# transfer function. A single training patient supplied the target spectrum.
EQ_HZ = (0, 5, 35, 60, 90, 115, 165, 240, 315, 400, 480, 550,
         600, 675, 750, 825, 925, 1050, 1200, 1500, 1750, 2000)
EQ_DB = (-40, 12, 11, 8, 4, 1, 0, -4, -2, 2, 8, 11,
         10, 3, -2, -4, -9, -13, -19, -24, -27, -34)
_EQ = signal.firwin2(401, EQ_HZ, 10 ** (np.array(EQ_DB) / 20),
                     fs=RATE, window=("kaiser", 7))
_WIN, _HOP = 256, 64
_TAPER = signal.windows.hann(_WIN, sym=False)
_FREQ = np.fft.rfftfreq(_WIN, 1 / RATE)
_WET = np.interp(_FREQ, [0, 75, 150, 1100, 1450, 2000], [0, 0, 1, 1, 0, 0])


@dataclass(frozen=True)
class Parameters:
    """One draw shared across modes, to support paired comparisons."""

    highpass_hz: float
    lowpass_hz: float
    subtraction: float
    floor_db: float
    memory_frames: int
    attack_ms: float
    release_ms: float
    ratio: float
    pcm_bits: int
    packet_samples: int
    loss_probability: float
    replay: bool


def _rng(seed, recording, stream):
    # Numeric ordinal only. Never derive parameters from a patient, label,
    # recorder name or waveform. Streams isolate parameter and packet draws.
    for value in (seed, recording):
        if not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError("Expected a non-negative integer seed and recording index")
    return np.random.default_rng([int(seed), int(recording), stream])


def parameters(seed=SEED, recording=0):
    """Expose the exact simulation settings for a given seed and ordinal."""
    rng = _rng(seed, recording, 0)
    u = rng.uniform
    return Parameters(u(75, 125), u(510, 750), u(2.5, 4.5), u(-27, -16),
                      int(rng.integers(35, 85)), u(6, 18), u(100, 320),
                      u(2.5, 5), int(rng.integers(10, 14)),
                      int(rng.choice([32, 40, 64])), u(.006, .020),
                      bool(rng.integers(2)))


def _pcm(waveform):
    x = np.asarray(waveform)
    if x.ndim != 1 or not len(x) or x.dtype.kind != "f" or not np.isfinite(x).all():
        raise ValueError("Expected nonempty, finite, mono floating PCM at 4 kHz")
    # Include resampler overshoot, while catching floats in raw int16 units.
    if np.max(np.abs(x)) > 2:
        raise ValueError("Expected full-scale PCM units (e.g. int16 divided by 32768)")
    return x


def _eq(x):
    # Linear-phase equalizer with its fixed delay removed. Reflection avoids a
    # pressure step at the two recording edges. No per-cycle edge extension.
    pad = len(_EQ) // 2
    return signal.fftconvolve(np.pad(x, pad, mode="reflect"), _EQ, mode="valid")


def _bandpass(x, p):
    # Diaphragm-like alternate mode with causal phase and a broad passband.
    sos = signal.butter(4, [p.highpass_hz, p.lowpass_hz], fs=RATE,
                        btype="bandpass", output="sos")
    prefix = 256
    return signal.sosfilt(sos, np.pad(x, (prefix, 0), mode="reflect"))[prefix:]


def _stft(x):
    # Enough padding to give every original sample all four overlapping frames.
    padded = np.pad(x, (_WIN, _WIN + (-len(x)) % _HOP), mode="reflect")
    frames = sliding_window_view(padded, _WIN)[::_HOP]
    return rfft(frames * _TAPER, workers=1)


def _synthesize(spectrum, length):
    frames = irfft(spectrum, n=_WIN, workers=1) * _TAPER
    y = np.zeros((len(frames) - 1) * _HOP + _WIN)
    for i in range(_WIN // _HOP):
        part = frames[i::_WIN // _HOP].reshape(-1)
        y[i * _HOP:i * _HOP + len(part)] += part
    # Squared periodic Hann windows with 75% overlap sum to exactly 3/2.
    return y[_WIN:_WIN + length] / 1.5


def _mask(power, p, strength=1.0):
    """Trailing minimum-statistics estimate and spectral subtraction.

    A short average reduces periodogram variance. Its trailing minimum tracks
    the noise floor. Weakly smoothed, oversubtracted gains leave isolated
    residual bins (musical noise) with phase inherited from the recording.
    """
    short = uniform_filter1d(power, 9, axis=0, origin=4, mode="nearest")
    span = p.memory_frames
    floor = minimum_filter1d(short, span, axis=0, origin=(span - 1) // 2, mode="nearest")
    floor = np.maximum(floor, 0)
    posterior = .7 * power + .3 * uniform_filter1d(power, 3, axis=0, origin=1,
                                                  mode="nearest")
    gain2 = 1 - (strength * p.subtraction) * floor / np.maximum(posterior, 1e-24)
    gain = np.sqrt(np.clip(gain2, 10 ** (p.floor_db / 10), 1))
    return 1 + (gain - 1) * _WET


def _suppress(x, p, strength=1.0):
    spectrum = _stft(x)
    spectrum *= _mask(np.abs(spectrum) ** 2, p, strength)
    return _synthesize(spectrum, len(x))


def _pump_gain(x, p):
    """Sidechain RMS compressor with asymmetric attack and release."""
    block = 16  # 4 ms control rate
    z = np.pad(x, (0, (-len(x)) % block), mode="edge").reshape(-1, block)
    level = np.sqrt(np.mean(z * z, axis=1))
    # The threshold is relative to the complete recording, never the cycle.
    threshold = max(.65 * np.sqrt(np.mean(level * level)), 1e-12)
    desired = np.minimum(1, (threshold / np.maximum(level, 1e-12)) ** (1 - 1 / p.ratio))
    attack, release = 1 - np.exp(-4 / np.array([p.attack_ms, p.release_ms]))
    envelope = np.empty_like(level)
    last = desired[0]
    for i, target in enumerate(desired):
        last += (target - last) * (attack if target < last else release)
        envelope[i] = last
    return np.interp(np.arange(len(x)), np.arange(len(level)) * block + block / 2, envelope)


def _adc(x, bits):
    # Calibrate once per recording. Allow crest-factor headroom and bound the
    # gain on near-silence. Quantization is last, with no post-ADC rescaling.
    rms = np.sqrt(np.mean(x * x))
    gain = min(.09 / max(rms, 1e-12), .96 / max(np.max(np.abs(x)), 1e-12), 64.)
    steps = 2 ** (bits - 1)
    return (np.rint(x * (gain * steps)) / steps).astype(np.float32)


def _erase(y, p, rng):
    # Fixed-size packets, burst lengths of 1–3. Either mute or replay the last
    # received packet. Never delete samples or change the time axis.
    n = p.packet_samples
    count = len(y) // n
    if count < 2:
        return
    frames = y[:count * n].reshape(count, n)
    starts = np.flatnonzero(rng.random(count - 1) < p.loss_probability) + 1
    stop = 0
    for start in starts:
        if start < stop:
            continue
        stop = start + rng.choice([1, 2, 3], p=[.70, .22, .08])
        frames[start:stop] = frames[start - 1] if p.replay else 0


def transform(waveform, condition, recording):
    """Pass a whole recording through one channel before restoring cycle boundaries."""
    if condition not in ("degraded", "combined"):
        raise ValueError("Unknown channel condition")
    p = parameters(SEED, recording)
    x = _pcm(waveform).astype(np.float64, copy=False)
    severe = condition == "degraded"
    x = _bandpass(x, p) if severe else _eq(x)
    x = _suppress(x, p, 1.5 if severe else 1.0)
    out = _adc(x * _pump_gain(x, p), p.pcm_bits if severe else 16)
    if severe:
        _erase(out, p, _rng(SEED, recording, 1))
    return out


def altered(cycles, condition):
    """Apply the original channel in recording order, without inspecting annotations."""
    stems = cycles.stems
    cuts = np.r_[0, np.flatnonzero(stems[1:] != stems[:-1]) + 1, len(stems)]
    if not len(stems) or len(np.unique(stems)) != len(cuts) - 1:
        raise ValueError("Expected one contiguous block per recording")
    result = []
    for ordinal, (start, stop) in enumerate(zip(cuts[:-1], cuts[1:], strict=True)):
        samples = cycles.signals[start:stop]
        bounds = np.rint(cycles.bounds[start:stop] * RATE)
        lengths = np.array([len(x) for x in samples])
        if (np.any(bounds[1:, 0] != bounds[:-1, 1])
                or not np.array_equal(bounds[:, 1] - bounds[:, 0], lengths)):
            raise ValueError("Sample boundaries must meet within each recording")
        x = np.concatenate(samples).astype(np.float32, copy=False)
        result.extend(np.split(transform(x, condition, ordinal), lengths.cumsum()[:-1]))
    return result
