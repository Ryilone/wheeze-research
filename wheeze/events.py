"""Verify the separate ICBHI event times for training recordings only."""

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

from .data import partition, patient
from .fetch import ARCHIVE, SPLIT, cache_verified

EVENTS = ("https://raw.githubusercontent.com/dsimop/ARDAS/"
          "ea487de7d1c5c75a5eceaa84142b865f980bff67/"
          "ICBHI_final_database/Respiratory_Sound_Database/events")
MANIFEST = "d960c80ebc4aecd6ffbad9c482477e13548b841f1e302d051561e0147bb7476d"


def parse(content):
    for line in content.decode("utf-8-sig").splitlines():
        if not line.strip():
            continue
        start, end, name = line.split()
        lo, hi = float(start), float(end)
        if name not in {"wheeze", "crackle"} or not (0 <= lo < hi and isfinite(hi)):
            raise ValueError("Unexpected event row")
        yield lo, hi, name


def _fetch(filename):
    with urlopen(f"{EVENTS}/{filename}", timeout=30) as response:
        data = response.read(100_001)
    if len(data) > 100_000:
        raise ValueError("Oversized event file")
    return data


def _training_names(stems, split_text):
    """Reject test patients, incomplete sets and ambiguous suffixes before any I/O."""
    rows = [line.split() for line in split_text.splitlines() if line.strip()]
    held = {patient(s) for s, role in rows if role == "test"}
    official = {s.rsplit("_", 1)[0]: s for s, role in rows if patient(s) not in held}
    keys = [s.rsplit("_", 1)[0] for s in stems]
    if (not held or not keys or any(role not in {"train", "test"} for _, role in rows)
            or len({s.rsplit("_", 1)[0] for s, _ in rows}) != len(rows)
            or set(keys) != official.keys() or len(official) != len(keys)):
        raise ValueError("Expected exactly the repaired ICBHI training recordings")
    filenames = [official[k] + "_events.txt" for k in keys]
    if any(Path(name).name != name or "\\" in name for name in filenames):
        raise ValueError("Bad event filename")
    return filenames


def _target(directory, name):
    path = directory / name
    if directory.parent.is_symlink() or directory.is_symlink() or path.is_symlink():
        raise ValueError("Unexpected symlink in the event cache")
    if path.exists() and (not path.is_file() or path.stat().st_size > 100_000):
        raise ValueError("Expected a small regular event file")
    return path


def training_files(stems, split_text, directory=None, *, download=False):
    """Use the official device suffix. Authenticate the complete training manifest.

    An explicit download without a directory is an in-memory annotation audit.
    Training always passes a directory and never initiates a download.
    """
    stems = list(stems)
    filenames = _training_names(stems, split_text)
    if directory is None and not download:
        raise ValueError("An offline event directory is required")

    def get(name):
        if directory is None:
            return _fetch(name)
        path = _target(directory, name)
        if download and not path.exists():
            return _fetch(name)
        return path.read_bytes()

    with ThreadPoolExecutor(max_workers=3) as pool:
        contents = list(pool.map(get, filenames))
    manifest = hashlib.sha256()
    for stem, content in zip(stems, contents):
        manifest.update(f"{hashlib.sha256(content).hexdigest()}  {stem}.txt\n".encode())
    if manifest.hexdigest() != MANIFEST:
        raise ValueError("Training event manifest mismatch")

    if download and directory is not None:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        for name, content in zip(filenames, contents):
            target = _target(directory, name)
            if not target.exists():
                with NamedTemporaryFile(dir=directory) as tmp:
                    tmp.write(content)
                    tmp.flush()
                    try:
                        cache_verified(Path(tmp.name), target)
                    except FileExistsError:
                        pass  # Check the other writer's bytes below.
            if _target(directory, name).read_bytes() != content:
                raise ValueError("Event cache changed during download")
    return contents


def read_training(archive, split_text, directory):
    if directory is None:
        raise ValueError("An offline event directory is required")
    train, _ = partition(archive, split_text)
    files = training_files(train, split_text, Path(directory))
    return {stem: tuple(parse(content)) for stem, content in zip(train, files)}


def main():
    parser = argparse.ArgumentParser(prog="python -m wheeze.events", description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    data = parser.parse_args().data_dir
    try:
        for source in (ARCHIVE, SPLIT):
            source.verify(data / source.name)
        text = (data / SPLIT.name).read_text(encoding="utf-8")
        with ZipFile(data / ARCHIVE.name) as archive:
            train, _ = partition(archive, text)
        training_files(train, text, data / "events", download=True)
        print(f"Verified {len(train)} training event files, SHA-256 {MANIFEST}")
    except (OSError, HTTPException, ValueError) as exc:
        parser.exit(1, f"Cannot prepare event annotations: {exc}\nSee the README for data access.\n")


if __name__ == "__main__":
    main()
