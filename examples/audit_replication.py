"""Post-evaluation check for identical sound segments across SPRSound and model inputs.

The detector never uses this audit. Exact patch matches can flag possible reuse,
but gain changes, resampling and noise can hide it. Matches cannot establish identity.
"""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from examples.audit_sources import _spr_pcm
from examples.audit_transfer import _patches, _quantize
from replication import acquire, record
from wheeze import auxiliary, data, fetch, fetch_hf, fetch_spr


class Patches:
    """Keep patch hashes in memory. Only totals leave this object."""

    def __init__(self):
        self.count = Counter()
        self.covered = Counter()
        self.values = defaultdict(set)
        self.owner = {}
        self.shared = defaultdict(set)

    def add(self, cohort, sound, person=None):
        patches = _patches(sound)
        self.count[cohort] += 1
        self.covered[cohort] += bool(patches)
        self.values[cohort].update(patches)
        if person is not None:
            for patch in patches:
                if self.owner.setdefault((cohort, patch), person) != person:
                    self.shared[cohort].add(patch)

    def summary(self):
        return {
            "groups": {
                key: {"recordings": n, "with_patches": self.covered[key],
                      "unique_patches": len(self.values[key])}
                for key, n in self.count.items()
            },
            "shared_between_children_within_release": {
                year: len(self.shared[year]) for year in record.YEARS
            },
            "shared_between_groups": {
                f"{a}_vs_{b}": len(self.values[a] & self.values[b])
                for a, b in combinations(self.count, 2) if b in record.YEARS
            },
        }


def audit(directory, receipt):
    """Check recordings as a whole, including unannotated spans. Never open ICBHI test WAVs."""
    root = directory / "sprsound"
    groups, content = acquire.verify(root)
    if content != receipt["content_sha256"]:
        raise ValueError("Later releases differ from the evaluation receipt")
    pool = Patches()
    for item in fetch.SPLIT, fetch.ARCHIVE:
        item.verify(directory / item.name)
    assignment = (directory / fetch.SPLIT.name).read_text(encoding="utf-8")
    with ZipFile(directory / fetch.ARCHIVE.name) as archive:
        train, _ = data.partition(archive, assignment)
        for stem in train:
            sound = data.read_audio(archive.read(data.ROOT + stem + ".wav"))
            pool.add("icbhi_train", _quantize(sound))
    for path in fetch_hf.verify_steth(directory / "hf-lung" / "train"):
        if not auxiliary.date_group(path)[1]:
            pool.add("hf_fit", auxiliary._samples(path))
    for split in ("train", "inter"):
        for row in fetch_spr.verify_cohort(root, split).rows:
            pool.add("spr_2022_" + split, _spr_pcm(row.wav.read(root)))
    for year in record.YEARS:
        for row in groups[int(year)]:
            pool.add(year, _spr_pcm(row.wav.read(root)), int(row.patient))
    report = pool.summary()
    counts = {"icbhi_train": 526, "hf_fit": 2777, "spr_2022_train": 1949, "spr_2022_inter": 355}
    counts.update({year: facts["eligible"] for year, facts in record.design()["years"].items()})
    if counts != pool.count:
        raise ValueError("Audit population differs from the planned recordings")
    return {"inputs_sha256": record.fingerprint(receipt), **report}


def main():
    from contextlib import redirect_stdout
    import sys

    parser = argparse.ArgumentParser(prog="python -m examples.audit_replication", description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--report-dir", type=Path, default=record.ROOT / "reports")
    args = parser.parse_args()
    try:
        receipt = record.read(args.report_dir, record.RECEIPT)
        result = record.read(args.report_dir, record.RESULT)
        if result["inputs_sha256"] != record.fingerprint(receipt):
            raise ValueError("Evaluation does not match the receipt")
        with redirect_stdout(sys.stderr):
            report = audit(args.data_dir, receipt)
    except (OSError, ValueError, KeyError, BadZipFile, EOFError):
        parser.exit(1, "Cannot audit local audio. Verify the evaluation and its inputs first.\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
