"""Check how many training patients contributed the nested validation detections."""

import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from wheeze import auxiliary, detector, evidence, joint, validation
from wheeze.cli import device_for
from wheeze.data import partition, read_cycles
from wheeze.experiment import _score_summary
from wheeze.fetch import ARCHIVE, SPLIT
from wheeze.metrics import confusion
from wheeze.model import patient_folds


def summarize(cycles, scores, folds, report):
    """Apply each saved inner cutoff only to its corresponding outer patients."""
    grouped = report["validation"]["calibration"]["grouped"]
    if _score_summary(scores) != grouped["scores"]:
        raise ValueError("Grouped predictions changed. Use a training report from this backend.")
    nested = report["stress_test"]
    selections = nested["inner_selections"]
    if [r["held_out_fold"] for r in selections] != np.unique(folds).tolist():
        raise ValueError("Missing or inconsistent outer groups")
    y, patients = cycles.y, cycles.patients
    marked = np.unique(patients[y == 1])
    result = {"patients_with_wheeze": len(marked)}
    for name, pooled in nested["pooled_confusion"].items():
        calls = np.zeros(len(y), dtype=bool)
        for row in selections:
            held = folds == row["held_out_fold"]
            cutoff = row["selection"][name]
            # An infeasible rule predicts negative for every cycle in this group.
            if cutoff is not None:
                calls[held] = scores[held] >= cutoff["threshold"]
            if confusion(y[held], calls[held]) != row["held_out_confusion"][name]:
                raise ValueError(f"Outer counts changed for {name}")
        if confusion(y, calls) != pooled:
            raise ValueError(f"Pooled counts changed for {name}")
        hits = np.unique(patients[calls & (y == 1)], return_counts=True)[1]
        recalls = [calls[(patients == p) & (y == 1)].mean() for p in marked]
        result[name] = {
            "true_positives": int(hits.sum()),
            "patients_with_true_positives": len(hits),
            "patients_with_wheeze_missed_entirely": len(marked) - len(hits),
            "most_true_positives_in_one_patient": int(hits.max(initial=0)),
            "true_positives_from_five_largest_contributors": int(np.sort(hits)[-5:].sum()),
            "patients_with_false_positives": len(np.unique(patients[calls & (y == 0)])),
            "mean_patient_recall": float(np.mean(recalls)),
        }
    return result


def run(archive, split, report, device, supplement):
    train, _ = partition(archive, split)
    cycles = read_cycles(archive, train)
    folds = patient_folds(cycles.y, cycles.patients)
    inputs = detector.transform(cycles.signals)
    parts = validation.cross_fit(inputs, cycles, folds, device, supplement=supplement)
    quiet = evidence.quiet_rates(cycles.signals, cycles.stems)
    _, scores = evidence.combine(parts, cycles.stems, cycles.bounds, quiet)
    return summarize(cycles, scores, folds, report)


def main():
    parser = argparse.ArgumentParser(prog="python -m examples.nested_patients", description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--training-report", type=Path, default=Path("reports/transfer_stress.json"))
    args = parser.parse_args()
    try:
        report = json.loads(args.training_report.read_text(encoding="utf-8"))
        if "stress_test" not in report or "test" in report:
            raise ValueError("Expected a training-only transfer_stress.json")
        device = device_for(report["provenance"]["device"])
        torch.set_num_threads(report["provenance"]["torch_threads"])
        for source in (SPLIT, ARCHIVE):
            source.verify(args.data_dir / source.name)
        split = (args.data_dir / SPLIT.name).read_text(encoding="utf-8")
        extra = joint.prepare(auxiliary.read_steth(args.data_dir / "hf-lung" / "train"))
        with ZipFile(args.data_dir / ARCHIVE.name) as archive, redirect_stdout(sys.stderr):
            result = run(archive, split, report, device, extra)
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"Cannot check nested results: {exc}\nSee docs/transfer-validation.md.\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
