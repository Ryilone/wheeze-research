"""Offline screen for exact 0.5 s patches across V4 training and development data.

Use --include-test only after lock. Shared patches do not establish patient
identity. Peak selection, resampling, gain changes and noise can conceal reuse.
"""

import argparse
import hashlib
import json
import wave
from collections import Counter
from itertools import combinations
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from examples.audit_transfer import _patches, _quantize
from wheeze import spr
from wheeze.auxiliary import _samples as read_steth_pcm, date_group
from wheeze.data import ROOT, partition, patient, read_audio
from wheeze.fetch import ARCHIVE, SPLIT
from wheeze.fetch_hf import verify_steth
from wheeze.fetch_spr import verify_cohort

TRAIN_WAV_SHA256 = "a08b5fb53b9a64091787002d57166120fdcd9ceb06df989e59b25a8649d5e22e"


def _spr_pcm(wav):
    # Use the same precision as ICBHI before rounding to 16-bit PCM. Include
    # unannotated regions and files without events, just as for ICBHI.
    return _quantize(spr.resample(spr._pcm(wav)))


def audit(directory, *, include_test=False):
    """Stream recordings one at a time and retain only distinct patch digests."""
    groups = ["spr_train_fit", "spr_train_dev", "icbhi_train", "hf_train_fit", "hf_train_dev"]
    if include_test:
        groups.extend(("icbhi_test", "spr_inter"))
    hashes = {group: set() for group in groups}
    recordings, covered = Counter(), Counter()
    first_owner = {"spr": {}, "icbhi": {}}
    repeated = {source: set() for source in first_owner}

    def add(group, pcm, owner=None):
        patches = _patches(pcm)
        recordings[group] += 1
        covered[group] += bool(patches)
        hashes[group].update(patches)
        if owner is not None:
            # Check all training patients, irrespective of any fold assignment.
            source = group.split("_")[0]
            for patch in patches:
                if first_owner[source].setdefault(patch, owner) != owner:
                    repeated[source].add(patch)

    SPLIT.verify(directory / SPLIT.name)
    split_text = (directory / SPLIT.name).read_text(encoding="utf-8")
    root = directory / "sprsound"
    spr_train = verify_cohort(root, "train").rows
    # An unpinned inter cohort must also stop the full ICBHI archive read.
    spr_inter = verify_cohort(root, "inter").rows if include_test else ()

    archive_path = directory / ARCHIVE.name
    # Verify a training-only WAV manifest without needing the entire ZIP digest.
    if include_test:
        ARCHIVE.verify(archive_path)
    with archive_path.open("rb", buffering=0) as stream, ZipFile(stream) as archive:
        train, test = partition(archive, split_text)
        digest = hashlib.sha256()
        for stem in train:
            raw = archive.read(ROOT + stem + ".wav")
            digest.update(f"{hashlib.sha256(raw).hexdigest()}  {stem}.wav\n".encode())
            add("icbhi_train", _quantize(read_audio(raw)), patient(stem))
        if digest.hexdigest() != TRAIN_WAV_SHA256:
            raise ValueError("Training WAV manifest mismatch")
        if include_test:
            for stem in test:
                add("icbhi_test", _quantize(read_audio(archive.read(ROOT + stem + ".wav"))))

    for row in spr_train:
        # Same patient assignment as spr.read_events, even for files with no events.
        held = int(spr._hash("spr-held-v1|" + row.patient)[:8], 16) % 100 < 20
        add("spr_train_dev" if held else "spr_train_fit", _spr_pcm(row.wav.read(root)), row.patient)
    for row in spr_inter:
        add("spr_inter", _spr_pcm(row.wav.read(root)))

    for path in verify_steth(directory / "hf-lung" / "train"):
        _, held = date_group(path)
        add("hf_train_dev" if held else "hf_train_fit", read_steth_pcm(path))

    if not all(recordings[group] for group in groups):
        raise ValueError("Empty audit group")
    return {
        "icbhi_training_wav_sha256": digest.hexdigest(),
        "shared_across_training_patients": {key: len(v) for key, v in repeated.items()},
        "groups": {
            group: {"recordings": recordings[group], "recordings_with_patches": covered[group],
                    "unique_patches": len(hashes[group])}
            for group in groups
        },
        "shared_hashes": {
            f"{a}_vs_{b}": len(hashes[a] & hashes[b]) for a, b in combinations(groups, 2)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--include-test", action="store_true",
                        help="After lock only, also check repaired ICBHI test and SPRSound inter")
    args = parser.parse_args()
    try:
        report = audit(args.data_dir, include_test=args.include_test)
    except (OSError, ValueError, BadZipFile, EOFError, wave.Error):
        parser.exit(1, "Cannot audit audio. Check the local V4 inputs.\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
