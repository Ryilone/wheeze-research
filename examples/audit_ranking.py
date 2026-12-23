"""After evaluation, bound what monotone combinations of the saved model's scores can do.

This diagnostic refits the fixed model once. It checks the original score
fingerprints before inspecting the ranking. It returns no weights or cutoffs.
"""

import argparse
import json
from fractions import Fraction
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from wheeze import auxiliary, detector, evidence, joint
from wheeze.cli import device_for
from wheeze.data import partition, read_cycles
from wheeze.experiment import _score_summary
from wheeze.fetch import ARCHIVE, SPLIT
from wheeze.ordering import bounds


def best_improving_counts(y, scores, reference):
    """Check every distinct score directly, with no split of a tied group."""
    best = counts = None
    positives, negatives = int(y.sum()), int(len(y) - y.sum())
    for value in np.unique(scores):
        selected = scores >= value
        tp = int(y[selected].sum())
        fp = int(selected.sum()) - tp
        tn = negatives - fp
        if tp <= reference["tp"] or tp + tn <= reference["tp"] + reference["tn"]:
            continue
        quality = Fraction(tp, tp + fp), tp
        if best is None or quality > best:
            best = quality
            counts = dict(tp=tp, fp=fp, tn=tn, fn=positives - tp)
    return counts


def audit(cycles, parts, report):
    """Reconcile the final ranking and the broader six-score bound."""
    _, previous = detector.combine(parts, cycles.stems, cycles.bounds)
    quiet = evidence.quiet_rates(cycles.signals, cycles.stems)
    local, final = evidence.combine(parts, cycles.stems, cycles.bounds, quiet)
    for key, z in (("previous", previous), ("local", local), ("transfer", final)):
        if _score_summary(z) != report["score_summary"][key]:
            raise ValueError(f"Changed {key} scores. Use the report from this backend.")
    single = bounds(cycles.y, {"transfer": final})
    ranking = report["descriptive_ranking_limits"]
    for suffix in ("zero_fp", "99_percent"):
        # In one dimension the eligible positives share a single ordering,
        # so the bound is exact and must agree with the threshold sweep.
        if single[f"tp_upper_bound_at_{suffix}"] != ranking[f"most_true_positives_at_{suffix}"]:
            raise ValueError("Mismatch with the original ranking limits")
    counts = best_improving_counts(cycles.y, final, report["goal"]["reference_confusion"])
    if counts != ranking["counts_at_highest_precision"]:
        raise ValueError("Mismatch with the original precision bound")
    all_scores = {**parts, "previous": previous, "transfer": final}
    return {
        "purpose": "Retrospective check only. No new predictions or decision rules.",
        "refit_score_sha256_float64_le": {
            name: _score_summary(z)["sha256_float64_le"] for name, z in all_scores.items()
        },
        "counts_at_highest_precision_with_both_improvements": counts,
        "transfer_only": single,
        "monotone_combinations": bounds(cycles.y, all_scores),
    }


def run(archive, split, supplement, device, report):
    train_stems, test_stems = partition(archive, split)
    train = read_cycles(archive, train_stems)
    model = joint.fit(detector.transform(train.signals), train.y, supplement, device)
    test = read_cycles(archive, test_stems)
    parts = model.components(detector.transform(test.signals))
    return audit(test, parts, report)


def main():
    parser = argparse.ArgumentParser(prog="python -m examples.audit_ranking", description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--report", type=Path, default=Path("reports/transfer.json"))
    args = parser.parse_args()
    try:
        report = json.loads(args.report.read_text(encoding="utf-8"))
        if "descriptive_ranking_limits" not in report or report["patient_overlap"] != 0:
            raise ValueError("Expected a completed patient-disjoint transfer evaluation")
        device = device_for(report["provenance"]["device"])
        torch.set_num_threads(report["provenance"]["torch_threads"])
        for source in (SPLIT, ARCHIVE):
            source.verify(args.data_dir / source.name)
        split = (args.data_dir / SPLIT.name).read_text(encoding="utf-8")
        extra = joint.prepare(auxiliary.read_steth(args.data_dir / "hf-lung" / "train"))
        with ZipFile(args.data_dir / ARCHIVE.name) as archive:
            result = run(archive, split, extra, device, report)
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"Cannot audit ranking: {exc}\nSee the README for reproduction steps.\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
