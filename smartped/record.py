"""Reproducibility record for the separate SMART-Ped study. Standard library only."""

from wheeze.protocol import ROOT, canonical, sha256
from .fetch import DOI, SOURCES


def manifest(root=ROOT):
    files = [root / "requirements.txt", root / "docs" / "smartped-plan.md"]
    for package in ("smartped", "wheeze"):
        files.extend(sorted((root / package).glob("*.py")))
    return {
        "dataset_doi": DOI,
        "inputs_sha256": {item.name: item.sha256 for item in SOURCES},
        "sources_sha256": {p.relative_to(root).as_posix(): sha256(p.read_bytes()) for p in files},
    }


def fingerprint():
    return sha256(canonical(manifest()))
