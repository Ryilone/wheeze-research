"""Validate the training commitment without the ML dependencies."""

from pathlib import Path
import re

from wheeze import protocol

SEEDS = (20261221, 20261222)
ROOT = Path(__file__).resolve().parents[1]
RULES = frozenset({"transfer", "timed", "detection", "transfer_strict", "timed_strict",
                   "precision", "timed_control", "transfer_control"})
PROBES = frozenset({"gain_0.5", "gain_2", "pink_20db", "trim_50ms", "isolated",
                    *(f"tone_{hz}hz_{db}db" for hz in (150, 250, 400) for db in (10, 20))})


def sources(root=ROOT):
    paths = [*sorted((root / "wheeze").glob("*.py")), *sorted((root / "followup").glob("*.py")),
             root / "requirements.txt", root / "docs" / "challenge-plan.md"]
    return {p.relative_to(root).as_posix(): protocol.sha256(p.read_bytes()) for p in paths}


def outcome(counts):
    ref, detection, precision = (counts[k] for k in ("transfer", "detection", "precision"))
    return {
        "detection": (detection["tp"] > ref["tp"]
                      and detection["tp"] + detection["tn"] > ref["tp"] + ref["tn"]),
        "precision": precision["tp"] > 0 and precision["fp"] == 0,
    }


def _check_support(folds, population):
    """Patient strata are dealt in order, beginning with those with any wheeze."""
    for name in ("patients", "patients_with_wheeze"):
        expected = [(population[name] + 4 - i) // 5 for i in range(5)]
        if [f[name] for f in folds] != expected:
            raise ValueError("Incomplete nested patient support")
    if (any(type(r[k]) is not int for r in folds
            for k in ("patients", "patients_with_wheeze", "cycles", "positives"))
            or any(not 0 < r["patients_with_wheeze"] <= r["positives"] < r["cycles"]
                   or r["patients"] > r["cycles"] for r in folds)
            or sum(r["cycles"] for r in folds) != population["cycles"]
            or sum(r["positives"] for r in folds) != population["positive_cycles"]):
        raise ValueError("Incomplete nested support")


def _check_decision(actual, expected):
    return actual.keys() == expected.keys() and all(actual[k] is v for k, v in expected.items())


def eligible(report):
    """Reconstruct the two separate objectives from all ten outer folds."""
    parts = report["nested"]["partitions"]
    if [p["seed"] for p in parts] != list(SEEDS):
        raise ValueError("Expected both recorded patient partitions")
    eligible = {"detection": True, "precision": True}
    population = report["training"]["icbhi_train"]
    seen = set()
    for partition in parts:
        folds = partition["folds"]
        _check_support(folds, population)
        # A renamed copy of one partition is not a second fit. These digests
        # detect accidental reuse without publishing patient assignments.
        for digest in [partition["decision_sha256"], *(f["base_selection_sha256"] for f in folds)]:
            if not re.fullmatch(r"[0-9a-f]{64}", digest) or digest in seen:
                raise ValueError("Missing or repeated nested fingerprint")
            seen.add(digest)
        for k in ("transfer", "detection", "precision"):
            for f in folds:
                c = f["outcomes"][k]
                if (set(c) != {"tp", "tn", "fp", "fn"}
                        or any(type(v) is not int or v < 0 for v in c.values())
                        or c["tp"] + c["fn"] != f["positives"] or sum(c.values()) != f["cycles"]):
                    raise ValueError("Invalid confusion matrix")
            for cell in ("tp", "tn", "fp", "fn"):
                n = sum(f["outcomes"][k][cell] for f in folds)
                actual = partition["metrics"][k][cell]
                if type(actual) is not int or actual != n:
                    raise ValueError("Nested counts differ from the five folds")
        passed = outcome(partition["metrics"])
        if not _check_decision(partition["pass"], passed):
            raise ValueError("Inconsistent per-partition decision")
        for k in eligible:
            eligible[k] &= passed[k]
    if not _check_decision(report["nested"]["eligible"], eligible):
        raise ValueError("Inconsistent joint eligibility")
    return eligible
