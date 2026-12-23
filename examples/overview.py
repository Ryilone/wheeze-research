"""Reconcile the portfolio's saved results and display each patient cohort separately."""

import argparse
import json
from pathlib import Path
import sys

from examples import (precision_bounds, replication_figure, verify_challenge, verify_confirmation,
                      verify_replication, verify_reports, verify_smartped)
from wheeze.confirmation_figure import figure


def compare(directory):
    """Reconcile studies before using any of their counts in the overview."""
    def read(name):
        return json.loads((directory / name).read_bytes())

    first, transfer = read("metrics.json"), read("transfer.json")
    verify_reports.verify(read("transfer_stress.json"), transfer)
    verify_reports.check_baseline(first, transfer)
    timed = verify_confirmation.verify_files(directory, directory)
    icbhi = timed["icbhi"]
    rows = {
        "Logistic regression": first["logistic_baseline"],
        "ICBHI ensemble": first,
        "Transfer": icbhi["previous"],
        "Timed primary": icbhi["decisions"]["primary"],
        "Timed confirmed": icbhi["decisions"]["confirmed"],
        "Timed strict": icbhi["decisions"]["strict"],
    }
    eligible = verify_challenge.verify_files(directory, directory)
    if any(eligible.values()):
        screen = read("challenge_training.json")["screen"]
        finalists = {"ridge": "Gliding tone", "robust": "Refit margin"}
        names = {"detection": "Same-time agreement",
                 "precision": finalists[screen["precision_finalist"]]}
        for key, row in read("challenge.json")["decisions"].items():
            rows[names[key]] = row

    phone = read("smartped.json")
    verify_smartped.verify(phone)
    chart = figure({name: row["confusion"] for name, row in rows.items()})
    return chart, rows, timed["sprsound"], phone


def check_replication(directory):
    """Keep later annotated events distinct from the first SPRSound test and the cycle study."""
    result = verify_replication.verify_files(directory, directory)
    if (directory / "replication.svg").read_bytes() != replication_figure.figure(result).encode():
        raise ValueError("Replication figure differs from the saved comparison")
    patches = json.loads((directory / "replication_audit.json").read_bytes())
    verify_replication.check_audit(patches, result)
    return result


def show(rows, events, phone, later):
    reference = rows["Transfer"]["confusion"]
    positive = reference["tp"] + reference["fn"]
    patients = rows["ICBHI ensemble"]["test"]["patients"]
    print(f'ICBHI  |  {sum(reference.values()):,} cycles from {patients} test patients  |  {positive} wheezes')
    print("Decision              TP   FP   FN    TN   Precision   Recall  Accuracy")
    for name, row in rows.items():
        c, m = row["confusion"], row["metrics"]
        p = "undefined" if m["precision"] is None else f'{m["precision"]:.2%}'
        print(f'{name:20} {c["tp"]:3} {c["fp"]:4} {c["fn"]:4} {c["tn"]:5} {p:>11}'
              f' {m["sensitivity"]:8.2%} {m["accuracy"]:9.2%}')
    print()
    print(precision_gap(rows["Timed primary"], reference))
    if "Refit margin" in rows:
        print()
        print(cutoff_limit(rows["Refit margin"]["confusion"], reference))
    print("\nSPRSound 2022 and SMART-Ped use different labels and decision rules")
    for cohort, source in (("SPRSound events", events), ("SMART-Ped recordings", phone)):
        row = source["decisions"]["strict"]
        if row is None:
            print(f"{cohort}  |  No strict rule available")
            continue
        c = row["confusion"]
        print(f'{cohort}  |  Strict  |  {c["tp"]} of {row["calls"]} calls correct'
              f'  |  {c["fn"]} of {c["tp"] + c["fn"]} wheezes missed')
    print("A few correct calls cannot establish precision in new patients.")
    print("\nSPRSound 2023–2025  |  Expert-delimited events  |  ", end="")
    verify_replication.table(later)
    print("Strict and primary use separate cutoffs. Each missed event counts against recall.")
    print(precision_bounds.explanation(later))
    print()
    print("Aggregate checks passed. No models were retrained. Research and education only.")


def precision_gap(row, reference):
    """Describe necessary changes and an optimistic bound from aggregate device counts."""
    c = row["confusion"]
    positive = c["tp"] + c["fn"]
    if positive != reference["tp"] + reference["fn"] or positive <= reference["tp"]:
        raise ValueError("An increase in recall requires the same cohort and at least one miss")
    # Even finding every wheeze only permits floor(positives / 99) false calls at 99%.
    extra = max(0, reference["tp"] + 1 - c["tp"])
    fewer = max(0, c["fp"] - positive // 99)
    device = row["by_device"]["Litt3200"]["confusion"]
    # Treat every decision on this one recorder as correct. All other calls stay unchanged.
    hits = c["tp"] + device["fn"]
    false = c["fp"] - device["fp"]
    ceiling = f"{hits / (hits + false):.2%}" if hits + false else "undefined"
    return (f'Timed primary needs at least {extra} more detections and {c["fp"]} fewer false calls'
            f'\nto beat transfer recall at 100% precision. Even with all {positive} wheezes found,'
            f'\n99% precision would require at least {fewer} fewer false calls.'
            f'\nCorrecting every Litt3200 error alone would leave {false} false calls'
            f'\nand at most {ceiling} precision. This is a hypothetical bound.')


def cutoff_limit(counts, reference):
    """Use one observed point. No individual scores or test threshold search."""
    positives = counts["tp"] + counts["fn"]
    if positives != reference["tp"] + reference["fn"]:
        raise ValueError("Mismatched wheeze totals")
    needed = reference["tp"] + 1
    if needed > positives:
        return "Transfer already found all wheezes."
    first = f"Improving transfer recall requires at least {needed} detections."
    if counts["tp"] >= needed or not counts["fp"]:
        return first
    # A higher cutoff cannot add detections. A lower one retains every
    # existing false alarm, even in the best case of finding all positives.
    best_case_calls = positives + counts["fp"]
    return (f'{first}\nLowering the refit margin cutoff keeps at least {counts["fp"]} false calls.'
            f'\nEven detecting all wheezes would cap precision at {positives}/{best_case_calls} '
            f'(about {positives / best_case_calls:.2%}) on this split.')


def main():
    parser = argparse.ArgumentParser(prog="python -m examples.overview", description=__doc__)
    if sys.version_info < (3, 10):
        parser.exit(1, "This interpreter lacks zip(strict=True). Use Python 3.13 as in the README.\n")
    parser.add_argument("--report-dir", type=Path, default=Path("reports"))
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--svg", action="store_true",
                        help="Write the ICBHI comparison SVG to stdout instead of checking it")
    output.add_argument("--html", action="store_true",
                        help="Write an offline, self-contained comparison of the checked reports")
    args = parser.parse_args()
    try:
        chart, rows, events, phone = compare(args.report_dir)
        if args.svg:
            sys.stdout.buffer.write(chart.encode())
            return
        if (args.report_dir / "overview.svg").read_bytes() != chart.encode():
            raise ValueError("Overview figure differs from the saved counts")
        later = check_replication(args.report_dir)
        if args.html:
            from examples.result_charts import render
            sys.stdout.buffer.write(render(rows, events, phone, later).encode("utf-8"))
        else:
            show(rows, events, phone, later["combined"])
    except (OSError, KeyError, TypeError, IndexError, AttributeError, ArithmeticError, ValueError) as exc:
        parser.exit(1, f"Cannot verify the portfolio reports. {exc}\n")


if __name__ == "__main__":
    main()
