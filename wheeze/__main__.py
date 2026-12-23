"""Reproduce the ICBHI wheeze experiment locally from verified inputs."""

import json
import sys
from contextlib import redirect_stdout
from zipfile import ZipFile

from .cli import arguments, device_for as _device, provenance
from .experiment import run
from .fetch import ARCHIVE, SPLIT
from .figure import figure

ORIGINAL_LOGISTIC_COUNTS = {"tn": 1816, "fp": 451, "fn": 330, "tp": 276}


def main():
    args = arguments("wheeze", __doc__)
    device = args.device
    split = (args.data_dir / SPLIT.name).read_text(encoding="utf-8")
    # Keep progress separate from machine-readable validation results.
    with ZipFile(args.data_dir / ARCHIVE.name) as archive, redirect_stdout(sys.stderr):
        report, predictions = run(archive, split, validation_only=args.validation_only,
                                  stress=args.stress_test, device=device,
                                  original_counts=ORIGINAL_LOGISTIC_COUNTS)

    report["provenance"] = provenance(device)
    content = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.validation_only and not args.stress_test:
        print(content, end="")
        return

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if args.stress_test:
        (out / "stress.json").write_text(content, encoding="utf-8")
        print(f"Saved {out / 'stress.json'}. No test recordings were evaluated.")
        return

    svg = figure(report, *predictions)
    (out / "evaluation.svg").write_text(svg, encoding="utf-8")
    (out / "metrics.json").write_text(content, encoding="utf-8")
    for name, result in (("Logistic", report["logistic_baseline"]),
                         ("Primary", report), ("Strict", report["strict"]),
                         ("Conservative", report["conservative"])):
        if result is None:
            print(f"{name} cutoff unavailable on training scores")
        else:
            print(name, json.dumps(result["metrics"], indent=2))
            print(result["confusion"])
    if not report["goal"]["logistic_counts_reproduced"]:
        print("Rerun logistic counts differ from the original. Goal checks use the original counts.")
    outcome = "met" if report["goal"]["met"] else "not met"
    print(f"99% precision with higher recall and accuracy at the strict cutoff: {outcome}")
    print(f"Saved {out / 'metrics.json'} and {out / 'evaluation.svg'}")


if __name__ == "__main__":
    main()
