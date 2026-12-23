"""Fetch the three pinned SMART-Ped v2 inputs into a local cache."""

import argparse
from http.client import HTTPException
from pathlib import Path

from wheeze.fetch import Source

DOI = "10.5281/zenodo.22676591"
URL = "https://zenodo.org/records/22676591/files/"
SPLIT, METADATA, AUDIO = (
    Source(name, f"{URL}{name}?download=1", digest) for name, digest in (
        ("TrainTest_Splits_kFold.xlsx", "2b31ae0a2b2e8f8e679fbb32838648f9d94d15e6edb697b3610867b518a9ff1f"),
        ("Study_metadata.xlsx", "04decdccdf1901694396597e43b9bc351f1f73bd5229d875f4e3204c31a09805"),
        ("SMART-Ped.zip", "5f5216e6b4158c5ede6d256b05269c7a810071c7b79d59cdbd8d23a48c820ab4"),
    )
)
SOURCES = SPLIT, METADATA, AUDIO


def cache(data_dir, *, download=False):
    directory = data_dir / "smart-ped"
    if data_dir.is_symlink() or directory.is_symlink():
        raise ValueError("Use a local data directory without symbolic links")
    if download:
        directory.mkdir(parents=True, exist_ok=True)
    for source in SOURCES:
        path = directory / source.name
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError("Expected a regular local file for each SMART-Ped input")
        if download:
            source.download(directory)
        else:
            source.verify(path)
    return directory


def main():
    parser = argparse.ArgumentParser(prog="python -m smartped.fetch", description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    try:
        cache(parser.parse_args().data_dir, download=True)
    except (OSError, HTTPException, ValueError) as exc:
        parser.exit(1, f"Download failed: {exc}\nSee the README for manual download steps.\n")


if __name__ == "__main__":
    main()
