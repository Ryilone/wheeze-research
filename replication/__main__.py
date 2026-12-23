"""Replicate the 2022 event detector on independent, identifiable SPRSound releases."""

import argparse
from http.client import HTTPException
from pathlib import Path

from . import acquire, record


def _sha(value):
    if not record.is_digest(value):
        raise argparse.ArgumentTypeError("expected a complete lowercase SHA-256")
    return value


def _parser():
    parser = argparse.ArgumentParser(prog="python -m replication", description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    for stage, help_text in (
        ("train", "Calibrate on 2022 training patients, refit and reproduce the earlier reference"),
        ("fetch", "Verify the training lock and download the eligible later pairs"),
        ("evaluate", "Refit, check inputs and predictions, then evaluate offline"),
    ):
        sub = commands.add_parser(stage, help=help_text)
        sub.add_argument("--data-dir", type=Path, default=Path("data"))
        sub.add_argument("--output-dir", type=Path, required=True)
        sub.add_argument("--reference-dir", type=Path, default=record.ROOT / "reports",
                         help="Directory containing the three earlier confirmation JSON reports")
        if stage != "fetch":
            sub.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
        if stage != "train":
            sub.add_argument("--expect-training", type=_sha, required=True, metavar="SHA256")
        if stage == "fetch":
            sub.add_argument("--expect-inputs", type=_sha, metavar="SHA256",
                             help="Check the receipt against a previous run")
        if stage == "evaluate":
            sub.add_argument("--expect-inputs", type=_sha, required=True, metavar="SHA256")
            sub.add_argument("--expect-predictions", type=_sha, metavar="SHA256",
                             help="Require identical predictions before joining outcomes")
    return parser


def run(args):
    out = args.output_dir
    forbidden = {"train": record.FILES, "fetch": record.FILES[1:],
                 "evaluate": record.FILES[2:]}[args.stage]
    if any((out / name).exists() for name in forbidden):
        raise ValueError("Existing study output. Use a fresh run directory for a new comparison")
    if args.stage != "train":
        training = record.read(out, record.TRAINING, args.expect_training)
        record.check_plan(training, args.reference_dir)
        if args.stage == "fetch":
            _, content = acquire.verify(args.data_dir / "sprsound", download=True)
            receipt = record.receipt(training, content)
            record.save(out, record.RECEIPT, receipt, expected=args.expect_inputs)
            return
        receipt = record.read(out, record.RECEIPT, args.expect_inputs)
        if receipt != record.receipt(training, receipt["content_sha256"]):
            raise ValueError("Acquisition receipt belongs to another comparison")

    import torch
    from wheeze.cli import device_for
    from . import experiment

    device = device_for(args.device)
    torch.set_num_threads(4)
    if args.stage == "train":
        training = experiment.train(args.data_dir, device, args.reference_dir)
        record.save(out, record.TRAINING, training)
        return
    report = experiment.evaluate(args.data_dir, out, device, training, receipt,
                                 args.reference_dir, args.expect_predictions)
    record.save(out, record.RESULT, report)
    for name, rules in report["combined"]["decisions"].items():
        for rule, outcome in rules.items():
            print(name, rule, outcome["confusion"], outcome["metrics"])


def main():
    parser = _parser()
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, HTTPException) as exc:
        parser.exit(1, f"Study stopped on {type(exc).__name__}. Check input or download access.\n")
    except (KeyError, ValueError, TypeError) as exc:
        parser.exit(1, f"Study stopped. {exc}\n")


if __name__ == "__main__":
    main()
