"""Break down the training-only recorder holdout using already selected cutoffs."""

import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from zipfile import ZipFile

import torch

from wheeze import detector
from wheeze.__main__ import _device
from wheeze.data import partition, read_cycles
from wheeze.fetch import ARCHIVE, SPLIT
from wheeze.metrics import confusion, device_summary
from wheeze.validation import cross_fit


def breakdown(cycles, scores, validation):
    """Reconcile every total before interpreting individual recorder counts."""
    results = {}
    for rule, reference in validation["calibration"]["device"].items():
        cutoff = validation["cutoffs"][rule]["threshold"]
        positive = scores >= cutoff
        if confusion(cycles.y, positive) != reference["confusion"]:
            raise ValueError(
                f"The {rule} counts changed. Use a training report from the same environment."
            )
        results[rule] = device_summary(cycles.y, cycles.patients, cycles.devices, positive)
    return results


def run(archive, split, report, device):
    train, _ = partition(archive, split)
    cycles = read_cycles(archive, train)
    # Each fit excludes every patient who used the held-out recorder, even if
    # that patient also has recordings from another device.
    components = cross_fit(detector.transform(cycles.signals), cycles, cycles.devices, device)
    _, scores = detector.combine(components, cycles.stems, cycles.bounds)
    return breakdown(cycles, scores, report["validation"])


def report_device(report):
    """A new backend needs its own training cutoffs and reference counts."""
    backend = report["provenance"]["device"]
    try:
        return _device(backend)
    except ValueError as exc:
        raise ValueError(
            f"The training report used {backend}, which is unavailable here. "
            "Run python -m wheeze --stress-test --output-dir runs/reproduction "
            "and retry with --training-report runs/reproduction/stress.json."
        ) from exc


def main():
    parser = argparse.ArgumentParser(prog="python -m examples.recorder_validation", description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--training-report", type=Path, default=Path("reports/stress.json"),
                        help="Use stress.json or redirected --validation-only JSON from this machine")
    args = parser.parse_args()
    try:
        report = json.loads(args.training_report.read_text(encoding="utf-8"))
        device = report_device(report)
        torch.set_num_threads(report["provenance"]["torch_threads"])
        for source in (SPLIT, ARCHIVE):
            source.verify(args.data_dir / source.name)
        split = (args.data_dir / SPLIT.name).read_text(encoding="utf-8")
        with ZipFile(args.data_dir / ARCHIVE.name) as archive, redirect_stdout(sys.stderr):
            result = run(archive, split, report, device)
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"Cannot reproduce recorder validation: {exc}\nSee docs/validation.md.\n")
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
