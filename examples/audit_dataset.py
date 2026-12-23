"""Inspect both partitions after evaluation. No model is trained or changed."""

import argparse
import hashlib
import json
import wave
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import numpy as np

from wheeze.data import ROOT, partition, patient, read_recording
from wheeze.fetch import ARCHIVE, SPLIT

ANNOTATION = {
    (0, 0): "neither", (1, 0): "crackles_only", (0, 1): "wheezes_only", (1, 1): "both",
}


def _inspect(archive, stems):
    """Keep only aggregate statistics and hashes, one recording at a time."""
    recordings, segments = set(), set()
    patients = defaultdict(set)
    formats = defaultdict(Counter)
    lengths = defaultdict(list)
    positives = Counter()
    labels = Counter()
    for stem in stems:
        device = stem.rsplit("_", 1)[1]
        patients[device].add(patient(stem))
        # Hash the PCM payload without its container metadata. WAV headers may
        # differ even when the encoded samples are identical.
        with archive.open(ROOT + stem + ".wav") as stream, wave.open(stream) as source:
            rate, bits = source.getframerate(), source.getsampwidth() * 8
            formats[device][f"{rate} Hz, {bits} bit"] += 1
            pcm = source.readframes(source.getnframes())
            recordings.add(hashlib.sha256(pcm).digest())

        for cycle, samples in read_recording(archive, stem):
            # Compare the exact resampled values that reach the feature extractors.
            segments.add(hashlib.sha256(np.ascontiguousarray(samples, dtype="<f8")).digest())
            lengths[device].append(cycle.end - cycle.start)
            positives[device] += cycle.wheeze
            labels[ANNOTATION[cycle.crackle, cycle.wheeze]] += 1

    summary = {
        "annotations": dict(labels),
        "by_device": {
            device: {
                "patients": len(patients[device]),
                "recording_formats": dict(formats[device]),
                "positive_cycles": positives[device],
                "negative_cycles": len(values) - positives[device],
                "median_cycle_seconds": round(median(values), 4),
            }
            for device, values in sorted(lengths.items())
        },
    }
    return summary, recordings, segments


def audit(archive, split_text):
    """Count unique exact matches across the same patient split as the experiment."""
    train, test = partition(archive, split_text)
    training, train_pcm, train_cycles = _inspect(archive, train)
    testing, test_pcm, test_cycles = _inspect(archive, test)
    return {
        "shared_patients": len(set(map(patient, train)) & set(map(patient, test))),
        "shared_pcm_payloads": len(train_pcm & test_pcm),
        "shared_resampled_cycles": len(train_cycles & test_cycles),
        "train": training,
        "test": testing,
    }


def main():
    parser = argparse.ArgumentParser(prog="python -m examples.audit_dataset", description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    directory = parser.parse_args().data_dir
    try:
        for source in (SPLIT, ARCHIVE):
            source.verify(directory / source.name)
        split_text = (directory / SPLIT.name).read_text(encoding="utf-8")
        with ZipFile(directory / ARCHIVE.name) as archive:
            result = audit(archive, split_text)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Cannot audit the dataset: {exc}\nSee the README for data access.\n")
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
