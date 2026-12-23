"""Recording background and corroboration for offline cycle scoring."""

from collections import defaultdict

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import rfft
from scipy.ndimage import uniform_filter1d
from scipy.special import expit, logsumexp

from .context import _aggregate, grouping, session_scores
from .data import RATE

WINDOW = 512
FREQUENCIES = np.fft.rfftfreq(WINDOW, 1 / RATE)
BREATH = (FREQUENCIES >= 140) & (FREQUENCIES < 900)
UPPER = (FREQUENCIES >= 350) & (FREQUENCIES <= 1150)
TAPER = np.hanning(WINDOW).astype(np.float32)
JOINT_SCALE = 1.35


def _spectrum(samples):
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected a finite, nonempty mono waveform")
    if len(x) < WINDOW:
        x = np.pad(x, (0, WINDOW - len(x)))
    frames = sliding_window_view(x, WINDOW)[::RATE // 50]
    magnitude = np.abs(rfft(frames * TAPER, workers=1))
    return 20 * np.log10(np.maximum(magnitude, 1e-10))


def _occupancy(spectra):
    """Fractional occupancy by prominent tones in the quieter half of a recording."""
    db = np.concatenate(spectra)
    activity = db[:, BREATH].mean(axis=1)
    quiet = activity < np.median(activity)
    if not quiet.any():
        quiet[:] = True
    # Both comparisons are relative to this same recording and microphone.
    local = db[quiet] - uniform_filter1d(db[quiet], 21, axis=1)
    floor = np.quantile(db[:, UPPER], 0.15, axis=0)
    prominence = np.clip((local[:, UPPER] - 6) / 6, 0, 1)
    activity = np.clip((db[quiet][:, UPPER] - floor - 3) / 12, 0, 1)
    return float((prominence * activity).mean(axis=0).mean())


def quiet_rates(signals, stems):
    """Compute background independently for every recording, with no labels."""
    if len(signals) != len(stems) or not len(stems):
        raise ValueError("Expected a waveform and a recording name for each cycle")
    files = defaultdict(list)
    for i, stem in enumerate(stems):
        files[stem].append(i)
    rates = np.empty(len(stems))
    for indices in files.values():
        rates[indices] = _occupancy([_spectrum(signals[i]) for i in indices])
    return rates


def _logmeanexp(values):
    return logsumexp(values) - np.log(len(values))


def _ramp(x):
    return np.clip(x, 0, 1)


def stages(parts, stems, bounds, quiet):
    """Combine the old acoustic views with a jointly trained network.

    Each score uses only the complete session containing its own cycle.
    All weights and offsets are fixed development choices. The outputs are
    uncalibrated ranking scores, including at the high-precision cutoff.
    """
    periodic, contrast, compressed, joint, quiet = (
        np.asarray(value, dtype=float)
        for value in (parts["periodicity"], parts["contrast"], parts["compressed"],
                      parts["joint"], quiet)
    )
    if not len(stems) or len(stems) != len(bounds) or any(
        a.shape != (len(stems),) or not np.isfinite(a).all()
        for a in (periodic, contrast, compressed, joint, quiet)
    ) or np.any((quiet < 0) | (quiet > 1)):
        raise ValueError("Expected aligned finite scores, background rates and cycle boundaries")

    sessions, aligned = grouping(stems, bounds)
    original = 0.50 * periodic + 0.25 * (contrast + compressed)
    local = 0.60 * original + 0.40 * JOINT_SCALE * joint

    # Subtract a bounded offset when even the weakest breaths score highly.
    floor = -0.5 * _aggregate(-2 * local, sessions, _logmeanexp)
    offset = np.clip(floor + 2, 0, 1.5)
    adjusted = local - offset
    neural = compressed - offset
    score = session_scores(adjusted, stems, bounds)

    # Look for at least one convincing event. Limit the score a weak cycle
    # can inherit from louder neighbors on the same microphone.
    anchor = np.maximum.reduce([
        neural, _aggregate(neural, sessions, _logmeanexp),
        _aggregate(adjusted, sessions, _logmeanexp),
    ])
    score -= np.clip(0.75 * (4 - anchor), 0, 2) * _ramp((score + 2) / 3)
    weaker = np.minimum(contrast - offset, neural)
    deficit = np.clip(_aggregate(weaker, stems, np.mean) - weaker, 0, 3)
    dip = np.clip(_aggregate(neural, stems, _logmeanexp) - 1 - neural, 0, 3)
    score -= 0.25 * (deficit + dip * _ramp((score - 1) / 2))
    difference = _aggregate(adjusted, aligned, np.mean) - adjusted
    score += 0.20 * np.clip(difference, -2, 2) * _ramp((score - 1) / 2)

    # Guard against recurring background tones and a persistent excess in
    # the single-corpus network compared with the same architecture trained
    # on both sources.
    background = (quiet + _aggregate(quiet, sessions, np.mean)) / 2
    score -= 0.75 * np.clip((background - 0.02) * 150, 0, 1.5) * _ramp((3 - score) / 2)
    excess = _aggregate(compressed - JOINT_SCALE * joint, sessions, np.mean)
    score -= 0.50 * np.clip(excess - 1, 0, 4) * _ramp((score + 2.5) / 2)

    # Bound the evidence a cycle can borrow when a local view disagrees.
    weakest = np.minimum.reduce([periodic, contrast, compressed, JOINT_SCALE * joint])
    bounded = np.minimum(score, weakest + 2.0)

    # Both the target and its peers must have local support. Repeated sites
    # and breaths are correlated, so the benefit grows only logarithmically.
    # Session length can still affect the score. A singleton has no support.
    support = expit(2 * (weakest - 1))
    others = np.maximum(_aggregate(support, sessions, np.sum) - support, 0)
    bonus = 1.5 * _ramp((score - 0.5) / 1.5) * np.log1p(support * others)
    return local, bounded, bounded + bonus


def combine(parts, stems, bounds, quiet):
    """Return the local and final scores for every cycle of a complete session."""
    local, _, final = stages(parts, stems, bounds, quiet)
    return local, final


def recording_bounds(parts, stems, bounds, quiet, scores):
    """Range of scores if any one *other* recording were missing, for calibration.

    Keep the complete score in the range. Within each session give every
    recording a number. All sessions can omit their kth recording together
    since neither scores nor background estimates cross session boundaries.
    The retained recordings are intact, so their quiet rates do not change.
    """
    stems, bounds, quiet = map(np.asarray, (stems, bounds, quiet))
    sessions, _ = grouping(stems, bounds)
    files = defaultdict(dict)
    rank = []
    for session, stem in zip(sessions, stems):
        group = files[session]
        rank.append(group.setdefault(stem, len(group)))
    rank = np.asarray(rank)
    count = np.asarray([len(files[key]) for key in sessions])
    lower, upper = scores.copy(), scores.copy()
    for k in range(count.max()):
        keep = (count > k) & (rank != k)
        if not keep.any():
            continue
        subset = {key: values[keep] for key, values in parts.items()}
        _, shifted = combine(subset, stems[keep], bounds[keep], quiet[keep])
        lower[keep] = np.minimum(lower[keep], shifted)
        upper[keep] = np.maximum(upper[keep], shifted)
    return lower, upper
