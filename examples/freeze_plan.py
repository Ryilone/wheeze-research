"""Bind the training choices, analysis code and protocol before reading either test set."""

import argparse
import json
import sys
from pathlib import Path

from wheeze.protocol import render, sha256


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="Writes the plan to stdout and evaluation arguments to stderr.",
    )
    parser.add_argument("training_report", type=Path, help="Training-only JSON from wheeze.confirm")
    args = parser.parse_args()
    try:
        training = json.loads(args.training_report.read_bytes())
        plan = render(training)
        sys.stdout.buffer.write(plan)
        sys.stdout.buffer.flush()
        selection = training["validation"]["selection_sha256"]
        print(f"--expect-plan {sha256(plan)} --expect-selection {selection}", file=sys.stderr)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Cannot build the evaluation plan. {exc}\n")


if __name__ == "__main__":
    main()
