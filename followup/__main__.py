"""Reproduce the follow-up challenge on the original patient split."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import torch

from wheeze import confirm, protocol
from wheeze.cli import device_for
from wheeze.fetch import ARCHIVE, SPLIT
from . import development, experiment, record as commitment


def read_record(path, expected):
    raw = path.read_bytes()
    if protocol.sha256(raw) != expected:
        raise ValueError("Training record SHA-256 mismatch")
    return json.loads(raw)


def main():
    parser = argparse.ArgumentParser(prog="python -m followup", description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, required=True, help="Existing reports are never replaced")
    parser.add_argument("--device", choices=("auto", "mps", "cpu", "cuda"), default="auto")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--screen-only", action="store_true", help="Stop before the nested fits")
    group.add_argument("--evaluate", type=Path, metavar="RECORD",
                       help="Evaluate qualifying rules from an earlier training-only record")
    parser.add_argument("--expect-training", metavar="SHA256", help="Required with --evaluate")
    parser.add_argument("--expect-base", metavar="SHA256",
                        help="Use an independent timed training fingerprint for a new screen")
    args = parser.parse_args()
    if (args.evaluate is None) != (args.expect_training is None):
        parser.error("Supply --evaluate and --expect-training together")
    if args.evaluate and args.expect_base is not None:
        parser.error("The evaluation must use the base fingerprint in its training record")
    name = "challenge.json" if args.evaluate else (
        "challenge_screen.json" if args.screen_only else "challenge_training.json")
    path = args.output_dir / name
    if path.exists():
        parser.error(f"Refusing to replace {path}. Choose a fresh output directory.")

    try:
        initial = commitment.sources()
        if args.evaluate:
            record = read_record(args.evaluate, args.expect_training)
            if record["sources_sha256"] != initial or "nested" not in record:
                raise ValueError("Expected a complete training record for these sources")
            if not any(commitment.eligible(record).values()):
                raise ValueError("Neither candidate passed both partitions. No test evaluation.")
        device = device_for(args.device)
        torch.set_num_threads(4)
        for source in (ARCHIVE, SPLIT):
            source.verify(args.data_dir / source.name)
        split = (args.data_dir / SPLIT.name).read_text(encoding="utf-8")
        with ZipFile(args.data_dir / ARCHIVE.name) as archive:
            study, info, test = confirm.prepare(archive, split, args.data_dir, device)
            if initial != commitment.sources():
                raise ValueError("Study sources changed while preparing the training data")
            if info["split"]["final_shared_patients"]:
                raise ValueError("Training and test patients must be disjoint")
            if args.evaluate:
                result = experiment.evaluate(
                    study, info, device, record, args.expect_training, archive, test,
                )
            else:
                result = experiment.train(
                    study, info, args.data_dir, device, screen_only=args.screen_only,
                    expected=args.expect_base or development.REFERENCE,
                )
        data = (json.dumps(result, allow_nan=False, indent=2, sort_keys=True) + "\n").encode()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(data)
        print(f"Saved {path} with SHA-256 {protocol.sha256(data)}")
        if "nested" in result:
            print("Eligible for the retrospective comparison", result["nested"]["eligible"])
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f"Challenge stopped. {exc}\nSee the README for reproduction steps.\n")


if __name__ == "__main__":
    main()
