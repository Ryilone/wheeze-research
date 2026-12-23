"""Bind the training choices, analysis code and protocol before reading either test set."""

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The first acquisition also checked the preselected Git tree metadata for
# the canonical year folders and the source license. Replay pins each cohort.
ACQUISITION_METADATA_SHA256 = "2bd8f48f3462b7d00a1d6080b3aeb207979005abe1565d12cff5468efa38f94c"
SHARED = ("split", "icbhi_train", "sprsound_train", "timing_disagreements", "hf_lung",
          "sprsound_for_icbhi_reference", "provenance", "validation")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def canonical(document):
    return json.dumps(document, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def _source(path):
    data = path.read_bytes()
    if path.name == "fetch_spr.py":
        # The file list is pinned in advance. Only this additional hash of
        # downloaded bytes can be filled in after the first acquisition.
        pattern = rb'(?m)^INTER_CONTENT_SHA256 = (?:None|"[0-9a-f]{64}")$'
        data, found = re.subn(pattern, b"INTER_CONTENT_SHA256 = None", data)
        if found != 1:
            raise ValueError("Expected exactly one inter-subject content pin")
    return sha256(data)


def build(training, root=ROOT):
    """Create the same manifest from either training-only command."""
    if set(training).difference((*SHARED, "stress_test")):
        raise ValueError("Expected a training-only report")
    choice = training["validation"].copy()
    digest = choice.pop("selection_sha256")
    if sha256(canonical(choice)) != digest:
        raise ValueError("Invalid training selection fingerprint")
    if training["split"]["final_shared_patients"] != 0:
        raise ValueError("Overlapping ICBHI patients")
    paths = [*sorted((root / "wheeze").glob("*.py")), root / "requirements.txt",
             root / "examples" / "freeze_plan.py", root / "examples" / "audit_sources.py",
             root / "examples" / "audit_transfer.py",
             root / "docs" / "confirmation-plan.md"]
    if not any(p.name == "fetch_spr.py" for p in paths):
        raise ValueError("Missing model package")
    return {
        "protocol": "docs/confirmation-plan.md",
        "sources_sha256": {p.relative_to(root).as_posix(): _source(p) for p in paths},
        "acquisition_metadata_sha256": ACQUISITION_METADATA_SHA256,
        "timing_disagreements": training["timing_disagreements"],
        "provenance": training["provenance"],
        "split": training["split"],
        "icbhi_train": training["icbhi_train"],
        "sprsound_train": training["sprsound_train"],
        "hf_lung": training["hf_lung"],
        "sprsound_for_icbhi_reference": training["sprsound_for_icbhi_reference"],
        "training_selection_sha256": digest,
        "transfer_selection_sha256": choice["transfer_selection_sha256"],
        "criteria": choice["criteria"],
        "icbhi_cutoffs": choice["cutoffs"],
        "sprsound_cutoffs": choice["sprsound_cutoffs"],
    }


def render(training, root=ROOT):
    return (json.dumps(build(training, root), allow_nan=False, indent=2, sort_keys=True) + "\n").encode()


def check(training, plan, receipt, evaluation, root=ROOT):
    """Check a local acquisition record against the complete training-only plan."""
    if plan != render(training, root):
        raise ValueError("Protocol, source files or training choices changed")
    for key in SHARED:
        if canonical(training[key]) != canonical(evaluation[key]):
            raise ValueError(f"Evaluation differs from training on {key}")
    spr = training["provenance"]["sprsound"]
    expected = {
        "content_sha256": evaluation["sprsound"]["content_sha256"],
        "protocol_sha256": sha256(plan),
        "commit": spr["commit"],
        "metadata_sha256": ACQUISITION_METADATA_SHA256,
        "selection_sha256": spr["file_lists_sha256"]["inter"],
        "split": "inter",
    }
    if receipt != expected:
        raise ValueError("SPRSound receipt does not match the evaluation plan or source")
    pin = re.search(rb'(?m)^INTER_CONTENT_SHA256 = "([0-9a-f]{64})"$',
                    (root / "wheeze" / "fetch_spr.py").read_bytes())
    if not pin or pin[1].decode() != expected["content_sha256"]:
        raise ValueError("Inter-subject content does not match the pinned checksum")
