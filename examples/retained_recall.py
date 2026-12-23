"""Check precision and recall together on the saved ICBHI breathing cycles."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

from examples import verify_challenge, verify_confirmation


# This example is specific to the repaired ICBHI split and the frozen transfer rule.
# A positive is an annotated wheeze, including wheeze with crackles.
TEST = dict(recordings=394, patients=49, patients_with_wheeze=26, cycles=2873,
            positive_cycles=606, prevalence=606 / 2873, positives_from_five_largest_contributors=309)
REFERENCE = dict(tp=430, fp=444, tn=1823, fn=176)
VIEWS = ["primary", "transfer", "context", "agreement", "bounded_agreement"]


def assess(row):
    """Check one ICBHI rule. Aggregate counts alone cannot verify patient identity."""
    if not isinstance(row, dict):
        raise ValueError("Expected an ICBHI report row")
    test = row.get("test")
    overlap = row.get("patient_overlap")
    if (test != TEST or any(type(test[k]) is not type(v) for k, v in TEST.items())
            or type(overlap) is not int or overlap != 0):
        raise ValueError("Expected the same ICBHI test cohort and no shared patients")
    c = row.get("confusion")
    if (not isinstance(c, dict) or c.keys() != REFERENCE.keys()
            or not all(type(v) is int and v >= 0 for v in c.values())
            or c["tp"] + c["fn"] != test["positive_cycles"] or sum(c.values()) != test["cycles"]):
        raise ValueError("Invalid counts for ICBHI cycles")

    tp, fp = c["tp"], c["fp"]
    precision = Fraction(tp, tp + fp) if tp + fp else None
    retained = tp >= REFERENCE["tp"]
    improved = tp > REFERENCE["tp"]
    accurate = tp + c["tn"] > REFERENCE["tp"] + REFERENCE["tn"]
    # Compare the exact fraction. Zero calls cannot pass either goal.
    enough = precision is not None and precision >= Fraction(99, 100)
    return dict(precision=precision, retained=retained, improved=improved, higher_accuracy=accurate,
                met=retained and precision == 1, precision_99=enough, met_99=retained and enough)


def shared_detections(c, changes):
    """Use paired transitions to distinguish keeping the count from keeping each hit."""
    lost, new = changes["lost_detections"], changes["new_detections"]
    if (type(lost) is not int or not 0 <= lost <= REFERENCE["tp"]
            or type(new) is not int or not 0 <= new <= REFERENCE["fn"]
            or REFERENCE["tp"] - lost + new != c["tp"]):
        raise ValueError("Inconsistent paired detections")
    return REFERENCE["tp"] - lost


def limits(bound):
    """Deductions from two published lower bounds. No access to individual scores."""
    errors = bound["minimum_total_errors_lower_bound"]
    higher = bound["minimum_fp_for_higher_recall_lower_bound"]
    zero = bound["tp_upper_bound_at_zero_fp"]
    if (bound["views"] != VIEWS or any(type(x) is not int or x < 0 for x in (errors, higher, zero))
            or errors > REFERENCE["fn"] + REFERENCE["fp"]
            or higher > TEST["cycles"] - TEST["positive_cycles"]):
        raise ValueError("Unexpected scope or values for the five-score bounds")
    # With at least the reference hit count, at most reference.fn errors can be misses.
    floor = errors - REFERENCE["fn"]
    return max(0, floor), max(floor + 1, higher), zero


def report(directory):
    """Verify the input reports before printing any comparison."""
    timed = verify_confirmation.verify_files(directory, directory)["icbhi"]
    eligible = verify_challenge.verify_files(directory, directory)
    if (timed["previous"]["confusion"] != REFERENCE or not timed["previous_reproduced"]
            or timed["frozen_transfer_reference"] != REFERENCE):
        raise ValueError("The reference transfer decisions must reproduce")
    rows = [("Timed " + name, timed, row) for name, row in timed["decisions"].items()]
    if any(eligible.values()):
        follow = json.loads((directory / "challenge.json").read_bytes())
        finalist = json.loads((directory / "challenge_training.json").read_bytes())["screen"]
        names = {"detection": "Same-time agreement",
                 "precision": {"robust": "Refit margin", "ridge": "Gliding tone"}[
                     finalist["precision_finalist"]]}
        rows.extend((names[key], follow, row) for key, row in follow["decisions"].items())
    hits = REFERENCE["tp"]
    floor, higher, zero = limits(timed["descriptive_evidence_limits"])
    text = [
        "ICBHI  |  2,873 cycles from 49 test patients  |  606 wheezes with or without crackles",
        f"Transfer detected {hits} and made {REFERENCE['fp']} false calls.",
        f"At 100% precision, matching recall needs {hits} hits and improving it needs {hits+1}.",
        f"At 99% precision, either count permits at most {hits//99} false calls.",
        "",
        "Rule                 Hits  False  Kept  Lost  New   Precision   Recall  Accuracy  Missed all  Goal",
    ]
    for name, study, row in rows:
        c, changes = row["confusion"], row["changed_calls"]
        verdict = assess(dict(test=study["test"], patient_overlap=study["patient_overlap"], confusion=c))
        kept = shared_detections(c, changes)
        p = verdict["precision"]
        precision = "undefined" if p is None else f"{float(p):.2%}"
        missed = row["patients_with_wheeze_missed_entirely"]
        text.append(f'{name:20} {c["tp"]:4} {c["fp"]:6} {kept:5} {hits-kept:5} {c["tp"]-kept:4}'
                    f' {precision:>11} {c["tp"]/TEST["positive_cycles"]:8.2%}'
                    f' {(c["tp"]+c["tn"])/TEST["cycles"]:9.2%} {missed:11}  {"yes" if verdict["met"] else "no"}')
    text.extend([
        "", "Kept counts the original detections found again. Lost and new use paired results.",
        "Missed all counts people in whom the rule missed every wheeze, out of 26 with wheezes.",
        "Goal requires 100% precision and at least as many detections as transfer in one rule.",
        "", "For rules that never reduce a call when any of the five timed scores rises,",
        f"the published bounds imply at least {floor} false calls at {hits} or more hits,",
        f"at least {higher} at {hits+1} or more, and at most {zero} hits with no false calls.",
        "These limits apply only to those scores on these cycles. They may be unattainable.",
        "This reused benchmark is for research and education only.",
    ])
    return "\n".join(text)


def main():
    parser = argparse.ArgumentParser(prog="python -m examples.retained_recall", description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    try:
        print(report(args.report_dir))
    except (OSError, KeyError, TypeError, IndexError, AttributeError, ArithmeticError, ValueError) as exc:
        parser.exit(1, f"Cannot check retained recall. {exc}\n")


if __name__ == "__main__":
    main()
