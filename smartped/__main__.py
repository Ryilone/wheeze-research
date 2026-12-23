"""Check or run the separate SMART-Ped whole-recording experiment."""

import argparse
import os
import wave
from pathlib import Path
from zipfile import BadZipFile

from .record import fingerprint


def main():
    parser = argparse.ArgumentParser(prog="python -m smartped", description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan-sha256", action="store_true", help="Print the study fingerprint and exit")
    mode.add_argument("--check-inputs", action="store_true", help="Verify and decode without fitting")
    mode.add_argument("--expect-plan", metavar="SHA256", help="Fit only if this fingerprint matches")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, help="New local report location for fitting")
    args = parser.parse_args()
    if args.expect_plan is not None and args.output_dir is None:
        parser.error("--expect-plan requires --output-dir")
    if args.plan_sha256:
        print(fingerprint())
        return
    # Set before importing the scientific stack, including Apple's Accelerate.
    for name in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"
    from . import data, experiment
    try:
        if args.check_inputs:
            cohort = data.load(args.data_dir, check_only=True)
            print(f"Verified {len(cohort.y):,} distinct recordings from {len(set(cohort.patient))} "
                  "children in five disjoint test folds.")
        else:
            experiment.run(args.data_dir, args.output_dir, args.expect_plan)
    except (OSError, ValueError, EOFError, wave.Error, BadZipFile, Warning) as exc:
        # Third-party errors can contain archive member names. Never echo those.
        parser.exit(1, f"SMART-Ped check failed ({type(exc).__name__}). See the README for "
                       "verified inputs, the expected plan and a fresh output directory.\n")


if __name__ == "__main__":
    main()
