"""Compare ICBHI training cycle flags with the separately published event times."""

import argparse
import json
from collections import Counter
from http.client import HTTPException
from pathlib import Path
from zipfile import ZipFile

from wheeze.data import ROOT, annotations, partition, patient
from wheeze.fetch import ARCHIVE, SPLIT
from wheeze.events import MANIFEST, parse as _events, training_files as _training_files


def audit(archive, split_text, directory=None, *, download=False):
    """Never open a held-out recording, cycle file or event file."""
    stems, _ = partition(archive, split_text)
    files = _training_files(stems, split_text, directory, download=download)
    types = ("wheeze", "crackle")
    mismatches = {kind: Counter() for kind in types}
    results = {kind: dict(events=0, flag_only=0, event_only=0) for kind in types}
    cycles = 0
    for stem, content in zip(stems, files):
        events = list(_events(content))
        for _, _, kind in events:
            results[kind]["events"] += 1
        for cycle in annotations(archive.read(ROOT + stem + ".txt").decode("utf-8")):
            cycles += 1
            present = {kind for lo, hi, kind in events if lo < cycle.end and cycle.start < hi}
            for kind in types:
                flag = bool(getattr(cycle, kind))
                if flag != (kind in present):
                    results[kind]["flag_only" if flag else "event_only"] += 1
                    mismatches[kind][patient(stem)] += 1
    for kind, counts in mismatches.items():
        results[kind].update(
            disagreements=sum(counts.values()), patients_with_disagreement=len(counts),
            disagreements_from_two_largest_contributors=sum(sorted(counts.values())[-2:]),
        )
    return {
        "partition": "training", "recordings": len(stems), "cycles": cycles,
        "event_files_without_rows": sum(not content.strip() for content in files),
        "manifest_sha256": MANIFEST, **results,
    }


def main():
    parser = argparse.ArgumentParser(prog="python -m examples.audit_annotations", description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--events-dir", type=Path, help="Use a local directory of *_events.txt files")
    source.add_argument("--fetch", action="store_true",
                        help="Read only the training annotations from the pinned public mirror")
    args = parser.parse_args()
    try:
        for item in (ARCHIVE, SPLIT):
            item.verify(args.data_dir / item.name)
        split = (args.data_dir / SPLIT.name).read_text(encoding="utf-8")
        with ZipFile(args.data_dir / ARCHIVE.name) as archive:
            result = audit(archive, split, args.events_dir, download=args.fetch)
    except (OSError, HTTPException, ValueError) as exc:
        parser.exit(1, f"Cannot compare annotations: {exc}\nSee the README for data access.\n")
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
