"""Read verified SPRSound BioCAS 2022 respiratory events offline."""

import json
import re
import wave
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from .data import RATE, CycleSet
from .fetch_spr import verify_cohort

POSITIVE = {"Wheeze", "Wheeze+Crackle"}
CRACKLE = {"Coarse Crackle", "Fine Crackle", "Wheeze+Crackle"}
KNOWN = POSITIVE | CRACKLE | {"Normal", "Rhonchi", "Stridor"}


@dataclass(repr=False)
class Events:
    """Time-ordered events within each file, with disjoint anonymous indices."""

    split: str
    content_sha256: str
    recordings: int
    audio: np.ndarray
    offsets: np.ndarray
    y: np.ndarray
    patients: np.ndarray
    held: np.ndarray | None
    kind: np.ndarray
    rec: np.ndarray
    loc: np.ndarray
    start_ms: np.ndarray
    end_ms: np.ndarray
    sr: np.int32 = np.int32(RATE)

    @property
    def signals(self) -> list[np.ndarray]:
        return [self.audio[a:b] for a, b in zip(self.offsets, self.offsets[1:])]

    @property
    def bounds(self) -> np.ndarray:
        return np.column_stack((self.start_ms, self.end_ms)) / 1000.0

    @property
    def stems(self) -> np.ndarray:
        # Each recording is a separate single-channel session for context.grouping.
        return np.asarray([f"{p}_{r}_p{loc}_sc_SPRSound"
                           for p, r, loc in zip(self.patients, self.rec, self.loc)])

    def as_cycles(self) -> CycleSet:
        """Use the common scoring interface. Each observation remains one event."""
        return CycleSet(
            signals=self.signals, stems=self.stems, bounds=self.bounds,
            patients=self.patients, devices=np.full(len(self.y), "SPRSound"),
            y=self.y, crackles=np.isin(self.kind, sorted(CRACKLE)).astype(np.int8),
        )


def _milliseconds(value) -> int:
    match = re.fullmatch(r"([0-9]{1,9})(?:\.0+)?", str(value))
    if not match:
        raise ValueError("Expected nonnegative integer milliseconds")
    return int(match[1])


def _events(data: bytes) -> list[tuple[int, int, str]]:
    annotation = json.loads(data, parse_float=Decimal)
    if (not isinstance(annotation, dict)
            or not isinstance(annotation.get("event_annotation"), list)):
        raise ValueError("Missing SPRSound event list")
    events = []
    for row in annotation["event_annotation"]:
        if (not isinstance(row, dict) or not isinstance(row.get("type"), str)
                or row["type"] not in KNOWN):
            raise ValueError("Unknown or malformed SPRSound event")
        start, end = _milliseconds(row.get("start")), _milliseconds(row.get("end"))
        if end <= start:
            raise ValueError("Expected positive event duration")
        events.append((start, end, row["type"]))
    events.sort()
    if any(a[1] > b[0] for a, b in zip(events, events[1:])):
        raise ValueError("Overlapping or duplicate SPRSound events")
    return events


def _pcm(wav: bytes):
    """Keep the source sample count for checking annotation boundaries."""
    # Some mono training files declare a four-byte block alignment. The wave
    # reader uses channels and sample width, so it decodes these files correctly.
    try:
        with wave.open(BytesIO(wav), "rb") as source:
            if (source.getnchannels(), source.getsampwidth(), source.getframerate(),
                    source.getcomptype()) != (1, 2, 8000, "NONE"):
                raise ValueError("Expected mono 16-bit 8 kHz PCM")
            frames = source.getnframes()
            pcm = source.readframes(frames)
    except (wave.Error, EOFError) as exc:
        raise ValueError("Invalid SPRSound WAV") from exc
    if not frames or len(pcm) != 2 * frames:
        raise ValueError("Empty or truncated SPRSound WAV")
    return np.frombuffer(pcm, dtype="<i2")


def resample(pcm):
    """Preserve double precision until after any duplicate-audio comparisons."""
    return resample_poly(pcm.astype(np.float64) / 32768.0, RATE, 8000)


def _recording(wav: bytes, annotation: bytes):
    """Resample the entire recording before slicing half-open event intervals."""
    events = _events(annotation)
    pcm = _pcm(wav)
    if not events:
        return
    if events[-1][1] * 8 > len(pcm):
        raise ValueError("Event exceeds the recording")
    sound = resample(pcm).astype(np.float32)
    for start, end, kind in events:
        yield start, end, kind, sound[start * RATE // 1000:end * RATE // 1000]


def _hash(value: str) -> str:
    return sha256(value.encode()).hexdigest()


def read_events(directory: Path, split: str) -> Events:
    """Read a complete 'train' or 'inter' cohort from the local data/sprsound directory."""
    directory = Path(directory)
    cohort = verify_cohort(directory, split)
    patients = sorted({r.patient for r in cohort.rows}, key=lambda p: _hash("spr-anon-p|" + p))
    names = sorted((r.stem for r in cohort.rows), key=lambda s: _hash("spr-anon-r|" + s))
    pid = {p: i for i, p in enumerate(patients, cohort.first_patient)}
    rec = {s: i for i, s in enumerate(names, cohort.first_recording)}
    segments, columns = [], []
    for row in cohort.rows:
        location = int(row.stem.split("_")[3][1])
        # Recheck each blob on use in case the cache changed after verification.
        wav = row.wav.read(directory)
        annotation = row.annotation.read(directory)
        for start, end, kind, segment in _recording(wav, annotation):
            columns.append((pid[row.patient], rec[row.stem], location, start, end, kind))
            segments.append(segment)
    if not segments:
        raise ValueError("No annotated SPRSound events")
    patient, recording, loc, start, end, kind = zip(*columns)
    held = None
    if split == "train":
        # The label-blind development partition is defined on the original patient IDs.
        dev = [i for p, i in pid.items() if int(_hash("spr-held-v1|" + p)[:8], 16) % 100 < 20]
        held = np.isin(patient, dev)
    return Events(
        split=split, content_sha256=cohort.content_sha256, recordings=len(cohort.rows),
        audio=np.concatenate(segments),
        offsets=np.cumsum([0, *map(len, segments)], dtype=np.int64),
        y=np.isin(kind, sorted(POSITIVE)).astype(np.int8), patients=np.asarray(patient, np.int32),
        held=held, kind=np.asarray(kind), rec=np.asarray(recording, np.int32),
        loc=np.asarray(loc, np.int8), start_ms=np.asarray(start, np.int32),
        end_ms=np.asarray(end, np.int32),
    )
