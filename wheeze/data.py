"""Read paired ICBHI recordings and annotations without extracting the Kaggle ZIP."""

from dataclasses import dataclass
from io import BytesIO
from math import gcd, isfinite
from zipfile import ZipFile

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

RATE = 4000
# The archive also contains a lower-case copy. Selecting one exact path avoids
# double-counting on Linux and conflicting paths on case-insensitive filesystems.
ROOT = "Respiratory_Sound_Database/Respiratory_Sound_Database/audio_and_txt_files/"


@dataclass(frozen=True)
class Cycle:
    start: float
    end: float
    crackle: int
    wheeze: int


def annotations(text: str) -> list[Cycle]:
    cycles = []
    for line in text.splitlines():
        if not line.strip():
            continue
        start, end, crackle, wheeze = line.split()
        if crackle not in {"0", "1"} or wheeze not in {"0", "1"}:
            raise ValueError(f"Invalid sound flags: {line}")
        cycle = Cycle(float(start), float(end), int(crackle), int(wheeze))
        if not (0 <= cycle.start < cycle.end and isfinite(cycle.end)):
            raise ValueError(f"Invalid cycle boundaries: {line}")
        if cycles and cycle.start < cycles[-1].end:
            raise ValueError(f"Overlapping cycles: {line}")
        cycles.append(cycle)
    if not cycles:
        raise ValueError("Missing cycle annotations")
    return cycles


def patient(stem: str) -> int:
    return int(stem.split("_", 1)[0])


def _assignments(split_text):
    return [line.split() for line in split_text.splitlines() if line.strip()]


def split_audit(archive, split_text, train, test):
    """Document the repair using split rows and ZIP directory metadata only."""
    def signatures(stems):
        # Identical files have the same length and checksum. This screen cannot
        # identify re-encoded audio, partial overlaps or shared sound sources.
        members = (archive.getinfo(ROOT + stem + ".wav") for stem in stems)
        return {(entry.file_size, entry.CRC) for entry in members}

    rows = _assignments(split_text)
    original = {
        side: {patient(stem) for stem, role in rows if role == side}
        for side in ("train", "test")
    }
    shared = original["train"] & original["test"]
    return {
        "rule": "all recordings of any patient with a test recording go to test",
        "original_shared_patients": len(shared),
        "recordings_moved_to_test": sum(
            role == "train" and patient(stem) in shared for stem, role in rows
        ),
        "final_shared_patients": len(set(map(patient, train)) & set(map(patient, test))),
        "shared_wav_size_crc32_pairs": len(signatures(train) & signatures(test)),
        "train_recordings": len(train),
        "test_recordings": len(test),
    }


def partition(archive: ZipFile, split_text: str) -> tuple[list[str], list[str]]:
    """Resolve the recording-level assignment to one partition per patient."""
    names = [name.removeprefix(ROOT) for name in archive.namelist() if name.startswith(ROOT)]
    wavs = sorted(name[:-4] for name in names if name.endswith(".wav"))
    labels = sorted(name[:-4] for name in names if name.endswith(".txt"))
    if not wavs or wavs != labels or len(set(wavs)) != len(wavs):
        raise ValueError("Expected unique, paired WAV and TXT files in the Kaggle v2 archive")

    rows = _assignments(split_text)
    if any(role not in {"train", "test"} for _, role in rows):
        raise ValueError("Unexpected split label")
    # One equipment suffix differs between the challenge list and Kaggle.
    # Confirm a one-to-one match on the first four fields, including patient.
    keys = [stem.rsplit("_", 1)[0] for stem in wavs]
    split_keys = [stem.rsplit("_", 1)[0] for stem, _ in rows]
    if sorted(keys) != sorted(split_keys) or len(set(keys)) != len(keys):
        raise ValueError("Recording list does not match the published split")

    # Test takes precedence, even when the same patient also has training rows.
    held_out = {patient(stem) for stem, role in rows if role == "test"}
    train = [stem for stem in wavs if patient(stem) not in held_out]
    test = [stem for stem in wavs if patient(stem) in held_out]
    if not train or not test or set(map(patient, train)) & set(map(patient, test)):
        raise ValueError("Expected two nonempty, patient-disjoint partitions")
    return train, test


def read_audio(data: bytes) -> np.ndarray:
    """Convert mono integer PCM, including left-justified 24-bit WAVs, to 4 kHz."""
    rate, samples = wavfile.read(BytesIO(data))
    if samples.ndim != 1 or samples.dtype.kind != "i" or rate < RATE:
        raise ValueError("Expected signed mono PCM sampled at 4 kHz or above")
    samples = samples.astype(np.float64) / (2 ** (8 * samples.dtype.itemsize - 1))
    if rate == RATE:
        return samples
    factor = gcd(rate, RATE)
    return resample_poly(samples, RATE // factor, rate // factor)


def read_recording(archive: ZipFile, stem: str):
    """Yield each annotation and the samples inside its [start, end) interval."""
    sound = read_audio(archive.read(ROOT + stem + ".wav"))
    cycles = annotations(archive.read(ROOT + stem + ".txt").decode("utf-8"))
    for cycle in cycles:
        left, right = round(cycle.start * RATE), round(cycle.end * RATE)
        if not 0 <= left < right <= len(sound):
            raise ValueError(f"Cycle outside audio in {stem}: {cycle}")
        yield cycle, sound[left:right]


@dataclass
class CycleSet:
    """Aligned columns for one partition. Labels stay separate from acoustic inputs."""

    signals: list[np.ndarray]
    stems: np.ndarray
    bounds: np.ndarray
    patients: np.ndarray
    devices: np.ndarray
    y: np.ndarray
    crackles: np.ndarray

    def take(self, mask):
        """Keep all columns in the same order for an inner training partition."""
        return CycleSet(
            [self.signals[i] for i in np.flatnonzero(mask)],
            self.stems[mask], self.bounds[mask], self.patients[mask],
            self.devices[mask], self.y[mask], self.crackles[mask],
        )

    def describe(self):
        _, counts = np.unique(self.patients[self.y == 1], return_counts=True)
        return {
            "recordings": len(np.unique(self.stems)),
            "patients": len(np.unique(self.patients)),
            "patients_with_wheeze": len(counts),
            "cycles": len(self.y),
            "positive_cycles": int(self.y.sum()),
            "prevalence": float(self.y.mean()),
            "positives_from_five_largest_contributors": int(np.sort(counts)[-5:].sum()),
        }


def read_cycles(archive: ZipFile, stems: list[str]) -> CycleSet:
    """Read just the named recordings in deterministic file and time order."""
    waves, names, bounds, wheeze, crackles = [], [], [], [], []
    for stem in stems:
        for cycle, samples in read_recording(archive, stem):
            waves.append(samples)
            names.append(stem)
            bounds.append((cycle.start, cycle.end))
            wheeze.append(cycle.wheeze)
            crackles.append(cycle.crackle)
    if not waves:
        raise ValueError("No cycles to extract")
    return CycleSet(
        signals=waves, stems=np.asarray(names), bounds=np.asarray(bounds),
        patients=np.array([patient(s) for s in names]),
        devices=np.array([s.rsplit("_", 1)[1] for s in names]),
        y=np.asarray(wheeze), crackles=np.asarray(crackles),
    )
