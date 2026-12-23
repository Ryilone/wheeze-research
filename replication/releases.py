"""Load later SPRSound events without exposing their labels to either model."""

from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
import json

import numpy as np

from wheeze import spr


@dataclass(repr=False)
class Inputs:
    """A recording number links events from one file for background estimation."""

    signals: list[np.ndarray]
    recordings: np.ndarray


@dataclass(repr=False)
class Batch:
    inputs: Inputs
    patients: np.ndarray
    audit: dict


def _ordered(data):
    """Use only the locations and the original order to identify each event."""
    annotation = json.loads(data, parse_float=Decimal)
    if not isinstance(annotation, dict) or not isinstance(annotation.get("event_annotation"), list):
        raise ValueError("Missing event list")
    intervals = []
    for index, item in enumerate(annotation["event_annotation"]):
        if not isinstance(item, dict):
            raise ValueError("Malformed event")
        lo, hi = (spr._milliseconds(item.get(k)) for k in ("start", "end"))
        if hi <= lo:
            raise ValueError("Event must have positive duration")
        intervals.append((lo, hi, index, item))
    return sorted(intervals)


def bounds(data):
    return [(lo, hi) for lo, hi, _, _ in _ordered(data)]


def outcomes(directory, rows):
    """Called separately after recording the digest of all predictions."""
    kinds = []
    for row in rows:
        for _, _, _, item in _ordered(row.annotation.read(directory)):
            kind = item.get("type")
            if not isinstance(kind, str) or kind not in spr.KNOWN:
                raise ValueError("Unknown event category")
            kinds.append(kind)
    return np.array(kinds), np.isin(kinds, sorted(spr.POSITIVE)).astype(np.int8)


def pcm_digest(samples):
    return sha256(np.asarray(samples, dtype="<i2").tobytes()).digest()


def prior_waves(directory, cohorts):
    """Hash full decoded recordings, including those without event labels."""
    return {pcm_digest(spr._pcm(row.wav.read(directory)))
            for cohort in cohorts for row in cohort.rows}


def load(directory, rows, seen):
    """Use the same whole-file resampling and event slices as the 2022 model.

    A shared set of full recording digests covers all earlier releases.
    Patient numbers are for evaluation only and never enter Inputs.
    """
    signals, recordings, patients = [], [], []
    overlapping = clipped = 0
    new = set()
    for i, row in enumerate(rows):
        pcm = spr._pcm(row.wav.read(directory))
        key = pcm_digest(pcm)
        if key in seen or key in new:
            raise ValueError("Repeated decoded recording across the selected files")
        new.add(key)
        spans = bounds(row.annotation.read(directory))
        if not spans:
            continue
        sound = spr.resample(pcm).astype(np.float32)
        last = 0
        for start, end in spans:
            # Allow integer millisecond rounding only at the recording's right edge.
            if start * 8 >= len(pcm) or end * 8 > len(pcm) + 8:
                raise ValueError("Event outside the recording")
            clipped += int(end * 8 > len(pcm))
            overlapping += int(start < last)
            last = max(last, end)
            signals.append(sound[start * 4:end * 4])
            recordings.append(i)
            patients.append(int(row.patient))
    if not signals:
        raise ValueError("No events found in the release")
    seen.update(new)
    audit = {
        "recordings": len(rows),
        "patients": len({row.patient for row in rows}),
        "recordings_with_events": len(set(recordings)),
        "patients_with_events": len(set(patients)),
        "events": len(signals),
        "events_overlapping_an_earlier_event": overlapping,
        "ends_clipped_by_at_most_one_ms": clipped,
    }
    return Batch(Inputs(signals, np.asarray(recordings)), np.asarray(patients), audit)
