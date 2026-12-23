"""Shared command-line options and provenance for the experiments."""

import argparse
import platform
from importlib.metadata import version
from pathlib import Path

import torch

from .fetch import ARCHIVE, SPLIT


def device_for(name):
    if name == "auto":
        if torch.backends.mps.is_available():
            return "mps"
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable. Use --device cpu instead.")
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu instead.")
    return name


def arguments(module, description, *, transfer=False):
    parser = argparse.ArgumentParser(prog=f"python -m {module}", description=description)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto",
                        help="Train on an available GPU or fall back to CPU")
    parser.add_argument("--validation-only", action="store_true",
                        help="Print training results without opening test recordings")
    parser.add_argument("--stress-test", action="store_true",
                        help="Run nested training-only checks and write a JSON report")
    if transfer:
        parser.add_argument("--expect-selection", metavar="SHA256",
                            help="Stop before evaluation if training decisions changed")
    if module == "wheeze.confirm":
        parser.add_argument("--expect-plan", metavar="SHA256",
                            help="Check the training choices, data, code and protocol before testing")
    args = parser.parse_args()
    try:
        args.device = device_for(args.device)
    except ValueError as exc:
        parser.error(str(exc))
    torch.set_num_threads(4)
    try:
        for source in (SPLIT, ARCHIVE):
            source.verify(args.data_dir / source.name)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Cannot verify dataset: {exc}\nSee the README for fetch and recovery steps.\n")
    return args


def provenance(device):
    return {
        "dataset": "ICBHI 2017 Respiratory Sound Database",
        "inputs_sha256": {s.name: s.sha256 for s in (ARCHIVE, SPLIT)},
        "python": platform.python_version(),
        "system": platform.system(),
        "architecture": platform.machine(),
        "packages": {p: version(p) for p in ("numpy", "scipy", "scikit-learn", "torch")},
        "device": device,
        "torch_threads": torch.get_num_threads(),
    }
