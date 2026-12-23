"""Score sustained tones in one cycle using band-limited autocorrelation."""

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import irfft, rfft
from scipy.ndimage import uniform_filter1d
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .data import RATE

CENTERS_HZ = (90, 120, 175, 225, 300, 400, 525, 700, 925, 1200)
FFT_SIZE = 512
HOP = RATE // 50  # 20 ms


def _bank(width, bandwidth):
    """Overlapping log-frequency filters, with modest high-frequency emphasis."""
    centers = np.array(CENTERS_HZ, dtype=np.float32)[:, None]
    freq = np.fft.rfftfreq(FFT_SIZE, 1 / RATE).astype(np.float32)
    ratio = np.maximum(freq, 1) / centers
    filters = np.exp(-0.5 * (np.log2(ratio) / bandwidth) ** 2) * ratio**2
    # Narrow bands and short windows raise the autocorrelation noise floor.
    scale = (400 / centers) ** 0.4 * (384 / width) ** 0.45 * (0.33 / bandwidth) ** 0.45
    return filters, scale


_BANKS = {384: [_bank(384, 0.25), _bank(384, 0.4)], 512: [_bank(512, 0.33)]}


def _smooth(x, n=9):
    return uniform_filter1d(x, n, axis=-1, mode="constant")


def _summaries(power, width, filters, scale):
    # Inverse transform of each band's power gives circular autocorrelation.
    ac = irfft(power[None] * filters[:, None], FFT_SIZE, workers=1)
    energy = np.maximum(ac[:, :, 0], 1e-12)
    lags = ac[:, :, width // 9:width // 4] / energy[:, :, None]
    # Heuristic noise-floor corrections. A sustained tone produces pronounced,
    # repeated peaks even at delays where broadband noise decorrelates.
    peak = (lags.max(axis=2) - 0.2 * scale) / (1 - 0.2 * scale)
    rms = (np.sqrt(np.mean(lags**2, axis=2)) - 0.095 * scale) / (0.58 - 0.095 * scale)
    tone = 0.5 * (peak + rms)

    # Suppress stationary tones and very quiet intervals within this cycle.
    activity = np.sqrt(energy / (energy + 0.4 * energy.mean(axis=1, keepdims=True)))
    periodic = (tone - 0.5 * tone.mean(axis=1, keepdims=True)) * activity
    residual = energy * (1 - np.clip(tone, 0, 0.9))
    noise = np.clip(np.log(residual / residual.mean(axis=1, keepdims=True)), -3, 3)

    strongest = _smooth(periodic[2:].max(axis=0))
    t = np.arange(len(strongest), dtype=np.float32)
    edge = np.minimum(1, (np.minimum(t, t[::-1]) + 1) / 10)
    # Contrast with low-pitch periodicity and concurrent aperiodic energy.
    traces = np.stack([
        strongest,
        strongest - 0.5 * _smooth(periodic[:2].max(axis=0)),
        strongest * edge,
        strongest + 0.08 * _smooth(noise[4:8].mean(axis=0)),
        strongest - 0.3 * _smooth(periodic[:3].max(axis=0)),
        strongest - 0.05 * _smooth(noise[:2].mean(axis=0)),
    ])
    return np.concatenate([traces.max(axis=1), traces.std(axis=1),
                           _smooth(traces, 20).max(axis=1)])


def features(samples):
    """Extract 54 summaries from 96 and 128 ms Hann windows at 4 kHz."""
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected one non-empty, finite 4 kHz mono waveform")
    x = x - x.mean()
    x /= max(np.max(np.abs(x)), 1e-12)
    if x.size < FFT_SIZE:
        x = np.pad(x, (0, FFT_SIZE - x.size))
    result = []
    for width, banks in _BANKS.items():
        frames = sliding_window_view(x, width)[::HOP] * np.hanning(width).astype(np.float32)
        power = np.abs(rfft(frames, FFT_SIZE, workers=1)) ** 2
        result.extend(_summaries(power, width, *bank) for bank in banks)
    return np.concatenate(result)


def _interactions(x):
    """Let the contribution of a band depend on overall tonal strength."""
    strength = np.tanh(x.mean(axis=1, keepdims=True))
    return np.column_stack([x, strength * np.tanh(x / 2)])


@dataclass
class PeriodicityModel:
    scaler: StandardScaler
    classifier: LogisticRegression
    center: float
    spread: float

    def scores(self, x):
        standardized = self.scaler.transform(np.asarray(x, dtype=float))
        logits = self.classifier.decision_function(_interactions(standardized))
        # Approximate the location and spread of the neural scores seen during
        # development. No statistics are fitted to the evaluation batch.
        return 2.8 * (logits - self.center) / self.spread - 1.5


def fit(x, y):
    """Fit features, classifier and logit normalization on training rows only."""
    x = np.asarray(x, dtype=float)
    scaler = StandardScaler().fit(x)
    features = _interactions(scaler.transform(x))
    # Keep regularization proportional to the curvature of the loss at the
    # intercept-only solution as the training sample size and prevalence vary.
    prevalence = np.mean(y)
    alpha = len(y) * prevalence * (1 - prevalence) / 4
    classifier = LogisticRegression(alpha=alpha, tol=1e-8, max_iter=500).fit(features, y)
    logits = classifier.decision_function(features)
    return PeriodicityModel(scaler, classifier, float(logits.mean()), max(float(logits.std()), 1e-8))
