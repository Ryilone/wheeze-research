"""Pool acoustic evidence inside one recording session, never across patients."""

from collections import defaultdict

import numpy as np
from scipy.special import expit, logit


def _aggregate(values, keys, reducer):
    groups = defaultdict(list)
    for i, key in enumerate(keys):
        groups[key].append(i)
    result = np.empty_like(values)
    for indices in groups.values():
        result[indices] = reducer(values[indices])
    return result


def _peer_mean(values, keys, simultaneous=None):
    """Count evidence from other breaths. No other breath means neutral support."""
    total = _aggregate(values, keys, np.sum)
    count = _aggregate(values, keys, len)
    if simultaneous is None:
        total -= values
        count -= 1
    else:
        total -= _aggregate(values, simultaneous, np.sum)
        count -= _aggregate(values, simultaneous, len)
    return np.divide(total, count, out=np.full_like(values, 0.5), where=count > 0)


def grouping(stems, bounds):
    """Session keys and simultaneous channels with identical cycle boundaries."""
    bounds = np.asarray(bounds, dtype=float)
    if (bounds.shape != (len(stems), 2) or not np.isfinite(bounds).all()
            or np.any(bounds[:, 0] < 0) or np.any(bounds[:, 1] <= bounds[:, 0])):
        raise ValueError("Expected one finite, positive-duration interval per cycle")
    sessions, aligned = [], []
    for i, (stem, (start, end)) in enumerate(zip(stems, bounds)):
        patient, index, _, mode, device = stem.split("_")
        session = (patient, index, mode, device)
        sessions.append(session)
        aligned.append((*session, start, end) if mode == "mc" else (i,))
    return sessions, aligned


def session_scores(scores, stems, bounds):
    """Produce one prediction per cycle using the complete associated session.

    ICBHI stems encode patient, recording index, chest location, acquisition mode
    and recorder. The index is a session proxy. Only multichannel files sharing
    exact reference boundaries can contribute simultaneous evidence.
    """
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not (len(scores) == len(stems) == len(bounds)):
        raise ValueError("Expected a recording name and time interval for every score")
    if not np.isfinite(scores).all():
        raise ValueError("Expected finite cycle scores")

    sessions, aligned = grouping(stems, bounds)
    recording = _aggregate(scores, stems, np.mean)
    concurrent = _aggregate(scores, aligned, np.max)
    # Average on a bounded scale so one extreme cycle has less influence on
    # other cycles in the session. The sigmoid is not a probability calibration.
    offset = 0.8
    bounded = _aggregate(expit(scores - offset), sessions, np.mean)
    session = logit(np.clip(bounded, 1e-12, 1 - 1e-12)) + offset
    pooled = 0.45 * scores + 0.15 * recording + 0.30 * session + 0.10 * concurrent

    # For strong detections, distinguish recurring tones from isolated peaks.
    # The adjustment ramps up between scores 1 and 3 and is bounded by ±1.5.
    # Other channels from this same breath cannot confirm recurrence.
    support = expit((scores - 2.0) / 0.5)
    peers = _peer_mean(support, stems) + _peer_mean(support, sessions, aligned) - 1
    return pooled + 1.5 * np.clip((pooled - 1) / 2, 0, 1) * peers
