"""Fetch only the optional HF_Lung_V1 stethoscope training pairs.

Heroic-Faith Medical Science, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
Files are unmodified from https://gitlab.com/techsupportHF/HF_Lung_V1.
"""

import argparse
import hashlib
import shutil
import subprocess
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory

from .fetch import Source, cache_verified

COMMIT = "2a77d37230b1673d332645e6c6afeea29900bcf9"
BASE = f"https://gitlab.com/techsupportHF/HF_Lung_V1/-/raw/{COMMIT}"
PART_SHA256 = (
    "49eb04a632247011f1857f583af45e07c9c46f0d89381160405b9c72fb59578c",
    "043dd053ee03c1f825c355719e2a30fe024c2aa9b3d59727a6606e74a197e9cc",
    "f0e53381456a1b4309ce0ac300989735967769591840ee8475d6d32e40f218d2",
    "7e8742b948e845f00859496308396ecd0268d061b6994c3e7f00001140a034d6",
    "6e71560d4e781ada01c041c971bec2887e8fd9c2912b1027d00b0fea138fa236",
    "3672dc44aab51c222fac16a61b4c2dbffb5f39da0d65a69f8ee9e3c9cc72f398",
    "bb50adfa693977ac727268e0b368c3cb0955e359da55fa0bb717d926351aa739",
    "b8693a509198bb2da66d2d08af3d1b0481116257b0850ce24ad96a18a089ce66",
    "84f50cac39edccf337d8acc1fd43914357696107d7ab36c58dede755f5b31f7a",
    "b0ff3979c8c02e84d782ae1a63a2571621b042ccb18a0cb419acc26292576ade",
)
PARTS = tuple(
    Source(f"train.7z.{i:03}", f"{BASE}/train.7z.{i:03}", digest)
    for i, digest in enumerate(PART_SHA256, 1)
)
TRAIN_SHA256 = "960d06f9a9971fecc6bf88091093a898851f6304971bb714e9d7aabc8761b1d2"
STETH_COUNT = 3254
STETH_SHA256 = "7639e922b7a714c679eeb1f2354167b797db2f131cbdbb75c830c1732a7a6bc5"


def _sha256(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular file at {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_steth(directory: Path) -> tuple[Path, ...]:
    """Verify every steth_ file in a train directory and return its sorted WAV paths."""
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"Expected a local training directory at {directory}")
    files = sorted(path for path in directory.iterdir() if path.name.startswith("steth_"))
    waves = tuple(path for path in files if path.suffix == ".wav")
    if len(waves) != STETH_COUNT or len(files) != 2 * STETH_COUNT:
        raise ValueError(f"Expected {STETH_COUNT} stethoscope WAV/label pairs in {directory}")

    # Hash the sha256sum lines in basename order, including each trailing newline.
    manifest = hashlib.sha256()
    for path in files:
        manifest.update(f"{_sha256(path)}  {path.name}\n".encode("utf-8"))
    if manifest.hexdigest() != STETH_SHA256:
        raise ValueError(f"Stethoscope manifest SHA-256 mismatch in {directory}")
    return waves


def _archive(root: Path, work: Path) -> Path:
    """Accept an existing archive or join individually verified, reusable volumes."""
    archive = root / "train.7z"
    if not archive.exists() and not archive.is_symlink():
        archive = work / archive.name
        with archive.open("xb") as out:
            for part in PARTS:
                path = root / part.name
                if path.is_symlink() or (path.exists() and not path.is_file()):
                    raise ValueError(f"Expected a regular file at {path}")
                if path.exists():
                    part.verify(path)
                else:
                    part.download(work)
                    # Publish only if the cache slot is still empty after the download.
                    cache_verified(work / part.name, path)
                with path.open("rb") as stream:
                    shutil.copyfileobj(stream, out)
    if _sha256(archive) != TRAIN_SHA256:
        raise ValueError("SHA-256 mismatch for train.7z")
    return archive


def fetch(data_dir: Path) -> None:
    root = data_dir / "hf-lung"
    train = root / "train"
    if train.exists() or train.is_symlink():
        verify_steth(train)
    else:
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root) as scratch:
            work = Path(scratch)
            archive = _archive(root, work)
            bsdtar = shutil.which("bsdtar")
            if not bsdtar:
                raise OSError(
                    f"bsdtar unavailable. Extract train/steth_*.wav and train/steth_*_label.txt "
                    f"from train.7z or its split volumes into {train} and rerun to verify."
                )
            members = ["train/steth_*.wav", "train/steth_*_label.txt"]
            subprocess.run([bsdtar, "-xf", archive, "-C", work, *members], check=True)
            verify_steth(work / "train")
            (work / "train").rename(train)
    print(f"Verified {STETH_COUNT} HF_Lung_V1 stethoscope training pairs in {train}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m wheeze.fetch_hf", description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    try:
        fetch(parser.parse_args().data_dir)
    except (OSError, HTTPException, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"HF_Lung_V1 fetch failed: {exc}\n")


if __name__ == "__main__":
    main()
