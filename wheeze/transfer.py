"""Evaluate the transfer model on the same patient split as the ICBHI-only model."""

import json
import sys
from contextlib import redirect_stdout
from zipfile import ZipFile

import numpy as np

from . import auxiliary, detector, development, evidence, fetch_hf, goal, joint, transfer_validation
from .cli import arguments, provenance
from .data import partition, read_cycles, split_audit
from .experiment import _evaluate, _score_summary
from .fetch import ARCHIVE, SPLIT
from .figure import figure
from .metrics import device_summary, difference, metrics, microphone_summary


def _compare(test, parts, validation, repeats, reference):
    """Score every cycle once, then compare at the preselected operating points."""
    previous_cutoff = validation["previous_primary"]["threshold"]
    _, previous = detector.combine(parts, test.stems, test.bounds)
    quiet = evidence.quiet_rates(test.signals, test.stems)
    local, scores = evidence.combine(parts, test.stems, test.bounds, quiet)
    result = {
        "test": test.describe(),
        "score_summary": {
            "previous": _score_summary(previous),
            "local": _score_summary(local),
            "transfer": _score_summary(scores),
        },
        "constant_baseline": metrics(test.y, np.zeros(len(test.y)), 0.5),
        "previous": _evaluate(test, previous, previous_cutoff, repeats),
    }
    old = result["previous"]
    for name, selection in validation["cutoffs"].items():
        if selection is None:
            result[name] = None
            continue
        point = _evaluate(test, scores, selection["threshold"], repeats,
                          (previous, previous_cutoff))
        point["change_from_previous"] = difference(point["metrics"], old["metrics"])
        point["target_check"] = goal.check(point["confusion"], reference)
        result[name] = point
    strict = result["strict"]
    result["goal"] = {
        "deciding_cutoff": "strict",
        "reference_confusion": dict(reference),
        "previous_counts_reproduced": old["confusion"] == reference,
        "met": strict is not None and strict["target_check"]["all_three"],
    }
    # This retrospective summary cannot affect any predictions or select a cutoff.
    result["descriptive_ranking_limits"] = goal.ranking(test.y, scores, reference)
    result["microphone_audit"] = microphone_summary(test, scores, validation["cutoffs"])
    return result, (test.y, scores, previous)


def run(archive, split_text, supplement, *, validation_only=False, stress=False, repeats=2000,
        device="cpu", expected_selection=None, reference=goal.REFERENCE, auxiliary_source=None):
    """Select on ICBHI training patients, optionally stopping before any test reads."""
    train_stems, test_stems = partition(archive, split_text)
    print(f"Reading {len(train_stems)} training recordings ...", flush=True)
    train = read_cycles(archive, train_stems)
    print(f"Extracting acoustic features for {device} ...", flush=True)
    inputs = detector.transform(train.signals)
    quiet = evidence.quiet_rates(train.signals, train.stems)
    selection, folds, scores = transfer_validation.validate(inputs, train, quiet, supplement, device)
    digest = selection["selection_sha256"]
    print(f"Training selection SHA-256 {digest}", flush=True)
    if expected_selection is not None and expected_selection != digest:
        raise ValueError("Training selection differs from the expected digest. Test data unopened.")
    report = {
        "split": split_audit(archive, split_text, train_stems, test_stems),
        "train": {
            **train.describe(),
            "by_device": device_summary(train.y, train.patients, train.devices),
        },
        "auxiliary": supplement.summary,
        "validation": selection,
    }
    if stress:
        report["stress_test"] = transfer_validation.stress_test(
            inputs, train, quiet, supplement, device, folds, scores, selection["cutoffs"]
        )
    if validation_only or stress:
        return report, None

    print("Refitting all branches on the full training partition ...", flush=True)
    model = joint.fit(inputs, train.y, supplement, device)
    del inputs
    print(f"Evaluating {len(test_stems)} held-out recordings ...", flush=True)
    test = read_cycles(archive, test_stems)
    overlap = np.intersect1d(train.patients, test.patients)
    if overlap.size:
        raise ValueError("Overlapping train and test patients")
    report["patient_overlap"] = int(overlap.size)
    parts = model.components(detector.transform(test.signals))
    evaluation, predictions = _compare(test, parts, selection, repeats, reference)
    report.update(evaluation)
    if auxiliary_source is not None:
        print("Checking the frozen model on reserved HF_Lung_V1 dates ...", flush=True)
        report["auxiliary_development"] = development.compare(auxiliary_source, model, selection)
    return report, predictions


def main():
    args = arguments("wheeze.transfer", __doc__, transfer=True)
    split = (args.data_dir / SPLIT.name).read_text(encoding="utf-8")
    with ZipFile(args.data_dir / ARCHIVE.name) as archive, redirect_stdout(sys.stderr):
        print("Verifying and transforming HF_Lung_V1 training audio ...", flush=True)
        try:
            source = auxiliary.read_steth(args.data_dir / "hf-lung" / "train")
            extra = joint.prepare(source)
        except (ValueError, OSError) as exc:
            sys.exit(f"Cannot prepare HF_Lung_V1: {exc}\nSee the README for the fetch command.")
        try:
            report, predictions = run(
                archive, split, extra, validation_only=args.validation_only,
                stress=args.stress_test, device=args.device, expected_selection=args.expect_selection,
                auxiliary_source=source,
            )
        except ValueError as exc:
            sys.exit(f"Evaluation stopped: {exc}")

    report["provenance"] = {
        **provenance(args.device),
        "auxiliary": {
            "dataset": "HF_Lung_V1 stethoscope subset of train.7z",
            "commit": fetch_hf.COMMIT,
            "stethoscope_manifest_sha256": fetch_hf.STETH_SHA256,
        },
    }
    content = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.validation_only and not args.stress_test:
        print(content, end="")
        return
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if args.stress_test:
        (out / "transfer_stress.json").write_text(content, encoding="utf-8")
        print(f"Saved {out / 'transfer_stress.json'}. No test recordings were evaluated.")
        return
    (out / "transfer.json").write_text(content, encoding="utf-8")
    print(f"Saved {out / 'transfer.json'}")
    if report["primary"] is not None:
        svg = figure(report, *predictions, transfer=True)
        (out / "transfer.svg").write_text(svg, encoding="utf-8")
        print(f"Saved {out / 'transfer.svg'}")
    elif (out / "transfer.svg").exists():
        print(f"Warning: no primary cutoff. Existing {out / 'transfer.svg'} is from an "
              "earlier run and does not describe these results.", file=sys.stderr)
    for name in ("previous", "primary", "high_precision", "strict"):
        point = report[name]
        if point is None:
            print(f"{name} cutoff unavailable on training scores")
        else:
            print(name, json.dumps(point["metrics"], indent=2))
            print(point["confusion"])
    if not report["goal"]["previous_counts_reproduced"]:
        print("Rerun counts differ. Goal checks use the original ICBHI-only counts.")
    outcome = "met" if report["goal"]["met"] else "not met"
    print(f"100% precision with higher recall and accuracy at the strict cutoff: {outcome}")


if __name__ == "__main__":
    main()
