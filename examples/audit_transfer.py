"""Optional post-evaluation check for exact 0.5 s patches in ICBHI and HF_Lung_V1.

Only selected patches of the quantized 4 kHz waveform are compared. Resampling,
gain changes or noise can hide reuse. Matches cannot establish patient identity.
"""

import argparse
import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
from scipy.ndimage import maximum_filter1d

from wheeze.auxiliary import _samples as read_steth_pcm, date_group
from wheeze.data import RATE, ROOT, partition, read_audio
from wheeze.fetch import ARCHIVE, SPLIT
from wheeze.fetch_hf import verify_steth

HALF = RATE // 4
RADIUS = RATE // 8


def _quantize(samples):
    """Convert normalized ICBHI samples to the same PCM scale as HF_Lung_V1."""
    return np.rint(samples * 32768).clip(-32768, 32767).astype("<i2")


def _patches(pcm):
    """Hash full patches centered on strict absolute peaks within ±125 ms."""
    if len(pcm) < 2 * HALF:
        return set()
    pcm = np.ascontiguousarray(pcm, dtype="<i2")
    magnitude = np.abs(pcm.astype(np.int32))  # abs(-32768) overflows int16.
    # One linear-time filter gives the maximum of the RADIUS samples ending
    # at each index. Compare both sides strictly to exclude ties and silence.
    trailing = maximum_filter1d(magnitude, RADIUS, origin=(RADIUS - 1) // 2)
    first, stop = HALF, len(pcm) - HALF + 1
    centers = magnitude[first:stop]
    peaks = (centers > trailing[first - 1:stop - 1]) & (
        centers > trailing[first + RADIUS:stop + RADIUS]
    )
    # The first eligible center is HALF samples in, so indices are patch starts.
    return {hashlib.sha256(pcm[i:i + 2 * HALF]).digest() for i in np.flatnonzero(peaks)}


def audit(archive, split_text, steth_paths):
    """Compare whole recordings from verified inputs, ignoring event boundaries."""
    hashes = {key: set() for key in ("icbhi_train", "icbhi_test", "hf_train", "hf_date_reserved")}
    counts = Counter()

    def add(group, pcm):
        counts[group] += 1
        hashes[group].update(_patches(pcm))

    train, test = partition(archive, split_text)
    for group, stems in (("icbhi_train", train), ("icbhi_test", test)):
        for stem in stems:
            add(group, _quantize(read_audio(archive.read(ROOT + stem + ".wav"))))
    for path in steth_paths:
        _, reserved = date_group(path)
        add("hf_date_reserved" if reserved else "hf_train", read_steth_pcm(path))

    return {
        "groups": {
            group: {"recordings": counts[group], "unique_patches": len(values)}
            for group, values in hashes.items()
        },
        "shared_hashes": {
            f"{a}_vs_{b}": len(hashes[a] & hashes[b]) for a, b in combinations(hashes, 2)
        },
    }


def main():
    parser = argparse.ArgumentParser(prog="python -m examples.audit_transfer", description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    directory = parser.parse_args().data_dir
    try:
        for source in (SPLIT, ARCHIVE):
            source.verify(directory / source.name)
        paths = verify_steth(directory / "hf-lung" / "train")
        split_text = (directory / SPLIT.name).read_text(encoding="utf-8")
        with ZipFile(directory / ARCHIVE.name) as archive:
            report = audit(archive, split_text, paths)
    except (OSError, ValueError, BadZipFile):
        # Verification errors can include filenames or digests.
        parser.exit(1, "Cannot audit audio. Check the local ICBHI and HF_Lung_V1 inputs.\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
