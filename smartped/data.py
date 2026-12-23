"""Read the verified SMART-Ped v2 archive in place. No raw files are exported."""

import struct
import wave
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import PurePosixPath
from zipfile import ZipFile

import numpy as np
from scipy.signal import resample_poly

from wheeze import periodicity
from wheeze.data import RATE
from . import fetch, sheet, tracks
from .model import Inputs

# (children, recordings) in each published test partition.
FOLDS = ((39, 298), (43, 294), (42, 304), (40, 301), (45, 303))
HEADER_COUNTS = {44: 1010, -44: 490}


@dataclass
class Cohort:
    y: np.ndarray
    patient: np.ndarray
    fold: np.ndarray
    x: Inputs | None


def _rows(path, name, schema):
    rows = sheet.rows(path, name)
    if not rows or any(rows[0].get(k) != v for k, v in schema.items()):
        raise ValueError("Unexpected column names")
    if any(not row.get(k) for row in rows[1:] for k in schema):
        raise ValueError("Incomplete recording metadata")
    return [tuple(row[k] for k in schema) for row in rows[1:]]


def _assignments(path, children):
    expected = [f"Fold_{i + 1}" for i in range(len(FOLDS))]
    if sheet.sheets(path) != expected:
        raise ValueError("Unexpected split sheets")
    held = {}
    for number, name in enumerate(expected, 1):
        rows = sheet.rows(path, name)
        if not rows or rows[0] != {"A": "Train_IDs", "B": "Test_IDs"}:
            raise ValueError("Unexpected split columns")
        train, test = ([r[k] for r in rows[1:] if k in r] for k in ("A", "B"))
        a, b = set(train), set(test)
        if (len(a) != len(train) or len(b) != len(test) or a & b or a | b != children
                or b.intersection(held) or len(b) != FOLDS[number - 1][0]):
            raise ValueError("Incomplete, repeated or overlapping patient split")
        held.update(dict.fromkeys(b, number))
    if set(held) != children:
        raise ValueError("Every patient needs exactly one evaluation fold")
    return held


def _index(directory):
    metadata = directory / fetch.METADATA.name
    rows = _rows(metadata, "recordings_metadata", {"A": "ID", "B": "File_name", "J": "ASWz"})
    technical = _rows(metadata, "audio_metadata", {
        "A": "file_name", "C": "samplerate", "D": "channels", "E": "samples", "F": "duration_sec",
    })
    specs = {name: values for name, *values in technical}
    names = {name for _, name, _ in rows}
    if (len(names) != len(rows) or len(specs) != len(technical) or set(specs) != names
            or any(label not in ("0", "1") for _, _, label in rows)):
        raise ValueError("Expected a one-to-one recording join with binary consensus labels")
    children = {p for p, _, _ in rows}
    held = _assignments(directory / fetch.SPLIT.name, children)
    codes = {p: i for i, p in enumerate(sorted(children))}
    y = np.array([int(v) for _, _, v in rows])
    patient = np.array([codes[p] for p, _, _ in rows])
    fold = np.array([held[p] for p, _, _ in rows])
    for i, (_, size) in enumerate(FOLDS, 1):
        labels = y[fold == i]
        if len(labels) != size or set(labels) != {0, 1}:
            raise ValueError("Published fold size or label support mismatch")
    return [(p, name, specs[name]) for p, name, _ in rows], Cohort(y, patient, fold, None)


def _members(archive):
    members = {}
    for entry in archive.infolist():
        path = PurePosixPath(entry.filename)
        if entry.is_dir() or "__MACOSX" in path.parts or path.name.startswith("._"):
            continue
        if path.suffix.lower() != ".wav" or path.name in members:
            raise ValueError("Unexpected archive member or duplicate recording")
        members[path.name] = (path.parent.name, entry)
    return members


def _decode(raw, specs):
    # The original files overstate or understate both lengths by exactly 44
    # bytes. Keep the intersection of the declared payload and available PCM.
    if (len(raw) < 44 or len(raw) % 2 or raw[:4] != b"RIFF"
            or raw[8:16] != b"WAVEfmt " or raw[36:40] != b"data" or raw[44:48] == b"RIFF"):
        raise ValueError("Unexpected PCM header layout")
    delta = struct.unpack_from("<I", raw, 40)[0] + 44 - len(raw)
    if abs(delta) != 44 or struct.unpack_from("<I", raw, 4)[0] + 8 - len(raw) != delta:
        raise ValueError("Unexpected WAV length discrepancy")
    with wave.open(BytesIO(raw), "rb") as source:
        rate = source.getframerate()
        samples = int(specs[2])
        pcm = source.readframes(source.getnframes())
        if not (source.getnchannels() == int(specs[1]) == 1 and source.getsampwidth() == 2
                and source.getcomptype() == "NONE" and rate == int(specs[0]) >= RATE
                and len(pcm) == 2 * samples == len(raw) - 44 + min(0, delta) and samples > 0
                and abs(float(specs[3]) - samples / rate) < 1e-5):
            raise ValueError("Decoded PCM disagrees with the released sample metadata")
    return pcm, rate, delta


def _unique(seen, data):
    digest = sha256(data).digest()
    if digest in seen:
        raise ValueError("Duplicate waveform in the cohort")
    seen.add(digest)


def load(data_dir, *, check_only=False):
    """Verify every input before use. Preserve recording worksheet order."""
    directory = fetch.cache(data_dir)
    index, result = _index(directory)
    counts = dict.fromkeys(HEADER_COUNTS, 0)
    decoded, resampled = set(), set()
    base, tones, formats = [], [], []
    with ZipFile(directory / fetch.AUDIO.name) as archive:
        members = _members(archive)
        if set(members) != {name for _, name, _ in index}:
            raise ValueError("Missing or extra recording in the archive")
        for i, (child, name, specs) in enumerate(index, 1):
            folder, entry = members[name]
            if folder != child:
                raise ValueError("Recording folder and participant disagree")
            pcm, rate, delta = _decode(archive.read(entry), specs)
            counts[delta] += 1
            _unique(decoded, pcm)
            x = np.frombuffer(pcm, "<i2").astype(float) / 32768
            audio = resample_poly(x, RATE, rate)
            _unique(resampled, audio.astype("<f8", copy=False).tobytes())
            if check_only:
                continue
            base.append(periodicity.features(audio))
            tones.append(tracks.features(audio))
            formats.append([np.log(len(x) / rate), rate, 16])
            if i % 250 == 0:
                print(f"Processed {i} recordings", flush=True)
    if counts != HEADER_COUNTS:
        raise ValueError("Unexpected distribution of WAV header lengths")
    if not check_only:
        result.x = Inputs(np.stack(base), np.stack(tones), np.array(formats))
    return result
