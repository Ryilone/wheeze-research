"""Download the two public, pinned inputs. Running the experiment itself is offline."""

import argparse
import hashlib
import shutil
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


def cache_verified(source: Path, destination: Path) -> None:
    """Store a verified temporary file without replacing a concurrent download."""
    try:
        destination.hardlink_to(source)
    except FileExistsError:
        raise
    except OSError:
        # Removable drives and some network filesystems lack hard links.
        with source.open("rb") as src:
            out = destination.open("xb")
            try:
                with out:
                    shutil.copyfileobj(src, out, length=1024**2)
            except BaseException:
                destination.unlink(missing_ok=True)
                raise


@dataclass(frozen=True)
class Source:
    name: str
    url: str
    sha256: str

    def verify(self, path: Path) -> None:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != self.sha256:
            raise ValueError(f"SHA-256 mismatch for {self.name}: received {digest}")

    def download(self, directory: Path) -> None:
        destination = directory / self.name
        if destination.exists():
            self.verify(destination)
            print(f"Already verified {destination}")
            return

        print(f"Fetching {self.name} ...", flush=True)
        with NamedTemporaryFile(dir=directory, delete=False) as tmp:
            partial = Path(tmp.name)
        try:
            with urlopen(self.url, timeout=90) as response, partial.open("wb") as out:
                for i, block in enumerate(iter(lambda: response.read(1024**2), b""), 1):
                    out.write(block)
                    if i % 256 == 0:
                        print(f"  {i} MiB", flush=True)
            self.verify(partial)
            cache_verified(partial, destination)
            print(f"Verified {destination}")
        finally:
            partial.unlink(missing_ok=True)


ARCHIVE = Source(
    "icbhi-kaggle-v2.zip",
    "https://api.kaggle.com/v1/datasets/download/vbookshelf/"
    "respiratory-sound-database?datasetVersionNumber=2",
    "631ff3c4a6afb3fbe2e00f7f94bfe7ec549f519a32006c83509424b99d150005",
)
SPLIT = Source(
    "official-split.txt",
    "https://raw.githubusercontent.com/davidesalvi/ICBHI_2017/"
    "fc7e64ded9c7e50267cbf7716942cc037d3b8471/data/ICBHI_challenge_train_test.txt",
    "5afa11096c3988d8aaefa5164c053c873f718e730fbb286d482f516b01f05c52",
)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m wheeze.fetch", description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    directory = parser.parse_args().data_dir
    directory.mkdir(parents=True, exist_ok=True)
    try:
        for source in (SPLIT, ARCHIVE):
            source.download(directory)
    except (OSError, HTTPException, ValueError) as exc:
        parser.exit(1, f"Download failed: {exc}\nSee the README for manual download steps.\n")


if __name__ == "__main__":
    main()
