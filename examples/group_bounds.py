"""Bound classifiers that assign one answer to all sites of an aligned breath.

Uses existing aggregates only. A metadata check can confirm the channel limit
without opening any member of the ZIP. No model is fitted or scored.
"""

import argparse
from collections import Counter
from fractions import Fraction
from pathlib import Path
from zipfile import ZipFile

from examples.verify_confirmation import verify_files
from wheeze import protocol


def max_sites(stems):
    """Upper bound on aligned channels, ignoring any boundary mismatches."""
    groups = Counter()
    for stem in stems:
        patient, index, _, mode, device = stem.split("_")
        if mode == "mc":
            groups[patient, index, mode, device] += 1
    return max(groups.values(), default=1)


def bounds(positives, mixed_positives, sites, previous_hits):
    """Optimistic counts with one label per group, using integer arithmetic."""
    if (not all(type(x) is int for x in (positives, mixed_positives, sites, previous_hits))
            or not 0 <= mixed_positives <= positives or not 0 <= previous_hits < positives
            or sites < 2):
        raise ValueError("Invalid support, channel count or comparison")
    free = positives - mixed_positives
    # At least one site in each mixed group is negative. Each group called
    # positive contributes at most sites - 1 hits and costs at least one FP.
    def groups_needed(hits):
        return (max(0, hits - free) + sites - 2) // (sites - 1)

    higher = range(previous_hits + 1, positives + 1)
    return {
        "tp_at_zero_fp": free,
        "tp_upper_at_99": max(t for t in range(positives + 1) if t >= 99 * groups_needed(t)),
        "fp_lower_for_gain": groups_needed(previous_hits + 1),
        "precision_upper_for_gain": max(Fraction(t, t + groups_needed(t)) for t in higher),
        # A site-specific detector can spend up to floor(t / 99) false
        # calls on whole mixed groups. The rest must get different calls.
        "different_groups_at_99": max(0, min(groups_needed(t) - t // 99 for t in higher)),
        "different_groups_at_100": groups_needed(previous_hits + 1),
    }


def check_directory(folder):
    """Use the same patient partition and recording keys as the experiment."""
    from wheeze import data
    from wheeze.fetch import ARCHIVE, SPLIT

    for source in (ARCHIVE, SPLIT):
        source.verify(folder / source.name)
    with ZipFile(folder / ARCHIVE.name) as archive:
        _, test = data.partition(archive, (folder / SPLIT.name).read_text(encoding="utf-8"))
    if max_sites(test) != 7:
        raise ValueError("The expected seven-site limit changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Also verify the site limit from ZIP metadata")
    args = parser.parse_args()
    reports = protocol.ROOT / "reports"
    try:
        if args.data_dir:
            check_directory(args.data_dir)
        test = verify_files(reports, reports)["icbhi"]
        mixed = test["microphones"]["primary"]["aligned_mixed"]
        positives = test["test"]["positive_cycles"]
        ref = test["previous"]["confusion"]["tp"]
        result = bounds(positives, mixed["positive_cycles"], 7, ref)
    except (OSError, ValueError, ImportError, KeyError) as exc:
        parser.exit(1, f"Cannot check bounds. {exc}\nSee the README for CPU setup.\n")
    print("One decision per aligned breath. Upper bounds only, no model predictions.")
    print("The seven-site limit was", "verified from metadata." if args.data_dir else "assumed.")
    print(f'{mixed["groups"]} mixed groups contain {mixed["positive_cycles"]} of {positives} wheezes.')
    print(f'At zero false calls, at most {result["tp_at_zero_fp"]} hits.')
    print(f'At 99% precision or better, at most {result["tp_upper_at_99"]} hits.')
    print(f'At {ref + 1} or more hits, at least {result["fp_lower_for_gain"]} false calls '
          f'and precision at most {float(result["precision_upper_for_gain"]):.2%}.')
    print("For site-specific calls at that recall, the minimum number of mixed groups")
    print(f'with different decisions is at least {result["different_groups_at_99"]} at 99% precision '
          f'and {result["different_groups_at_100"]} at 100% precision.')


if __name__ == "__main__":
    main()
