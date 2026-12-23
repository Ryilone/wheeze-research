"""Read verified HF_Lung_V1 stethoscope training pairs for auxiliary research."""

import hashlib
import wave
from dataclasses import dataclass
from datetime import date
from math import isfinite
from pathlib import Path

import numpy as np

from .data import RATE
from .fetch_hf import verify_steth

EVENTS = ("I", "E", "D", "Wheeze", "Rhonchi", "Stridor")
SAMPLES = 15 * RATE
FRAME_SAMPLES = RATE // 100  # 10 ms
FRAMES = SAMPLES // FRAME_SAMPLES
MIN_WHEEZE_FRAMES = 10
WINDOW_LENGTHS = (150, 200, 250, 350, 300, 250)  # In 10 ms units, totaling 15 s.


def intervals(development):
    """Yield a label-blind partition of each recording in 10 ms units.

    Keep the permutation stream independent of the development assignment.
    Reserved dates always use five equal three-second windows.
    """
    rng = np.random.default_rng(943)
    for i, reserved in enumerate(development):
        lengths = rng.permutation(WINDOW_LENGTHS)
        if reserved:
            lengths = (300,) * 5
        start = 0
        for length in lengths:
            stop = start + int(length)
            yield i, start, stop
            start = stop


@dataclass(repr=False)
class StethoscopeData:
    """One row per 15 s recording, with five consecutive 3 s windows per row.

    The development split groups recordings by shifted date, without patient IDs.
    The last axis of the 10 ms event indicators follows EVENTS.
    """

    samples: np.ndarray
    events: np.ndarray
    dates: np.ndarray
    development: np.ndarray

    @property
    def windows(self) -> np.ndarray:
        return self.samples.reshape(-1, 3 * RATE)

    @property
    def _wheeze_frames(self) -> np.ndarray:
        frames = self.events.reshape(-1, 300, len(EVENTS))
        return frames[:, :, EVENTS.index("Wheeze")].sum(axis=1)

    @property
    def labels(self) -> np.ndarray:
        return (self._wheeze_frames >= MIN_WHEEZE_FRAMES).astype(np.int64)

    @property
    def valid(self) -> np.ndarray:
        """Exclude windows containing only 1–9 frames of marked wheeze."""
        counts = self._wheeze_frames
        return (counts == 0) | (counts >= MIN_WHEEZE_FRAMES)

    @property
    def fit_mask(self) -> np.ndarray:
        return self.valid & ~self.development.repeat(5)

    @property
    def development_mask(self) -> np.ndarray:
        return self.valid & self.development.repeat(5)

    def training_windows(self):
        """Vary window duration without using event locations to draw the boundaries.

        Use the same permutation stream for all files, then take only fitting dates.
        This preserves the ordering of the public, digest-verified manifest.
        """
        for i, start, stop in intervals(self.development):
            if self.development[i]:
                continue
            frames = self.events[i, start:stop, EVENTS.index("Wheeze")].sum()
            if frames == 0 or frames >= MIN_WHEEZE_FRAMES:
                section = self.samples[i, start * FRAME_SAMPLES:stop * FRAME_SAMPLES]
                yield section, int(frames >= MIN_WHEEZE_FRAMES)


def _samples(path: Path) -> np.ndarray:
    try:
        with wave.open(str(path), "rb") as source:
            if source.getparams()[:4] != (1, 2, RATE, SAMPLES):
                raise ValueError("Expected 15 s of mono 16-bit PCM at 4 kHz")
            pcm = source.readframes(SAMPLES)
    except (EOFError, wave.Error) as exc:
        raise ValueError("Invalid stethoscope WAV") from exc
    if len(pcm) != 2 * SAMPLES:
        raise ValueError("Truncated stethoscope WAV")
    return np.frombuffer(pcm, dtype="<i2")


def _position(timestamp: str) -> float:
    if not timestamp.startswith("00:00:"):
        raise ValueError("Expected a 00:00:seconds timestamp")
    position = float(timestamp[6:]) * RATE
    if not isfinite(position):
        raise ValueError("Expected a finite timestamp")
    return position


def _frame(position: float) -> int:
    """Round to PCM samples first, then to 10 ms frame edges (ties to even)."""
    frame = round(round(position) / FRAME_SAMPLES)
    return max(0, min(FRAMES, frame))


def _read_events(path: Path, events: np.ndarray) -> None:
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        name, start, stop = line.split()
        if name not in EVENTS:
            raise ValueError(f"Unknown stethoscope event {name!r}")
        lo, hi = _position(start), _position(stop)
        if hi <= lo:
            raise ValueError("Expected a positive event duration")
        events[_frame(lo):_frame(hi), EVENTS.index(name)] = 1


def date_group(path: Path) -> tuple[str, bool]:
    """Return the shifted date and whether it is reserved for development."""
    day = path.stem.removeprefix("steth_")[:8]
    if len(day) != 8 or not day.isdecimal():
        raise ValueError("Expected a shifted YYYYMMDD date")
    date.fromisoformat(day)
    digest = hashlib.sha256(day.encode()).hexdigest()
    return day, int(digest[:8], 16) % 5 == 0


def read_steth(directory: Path) -> StethoscopeData:
    """Read the verified stethoscope subset in a local HF_Lung_V1 train directory."""
    paths = verify_steth(directory)
    n = len(paths)
    samples = np.empty((n, SAMPLES), dtype=np.int16)
    events = np.zeros((n, FRAMES, len(EVENTS)), dtype=np.uint8)
    dates = np.empty(n, dtype="U8")
    development = np.empty(n, dtype=bool)
    for i, path in enumerate(paths):
        dates[i], development[i] = date_group(path)
        samples[i] = _samples(path)
        _read_events(path.with_name(path.stem + "_label.txt"), events[i])
    return StethoscopeData(samples, events, dates, development)
