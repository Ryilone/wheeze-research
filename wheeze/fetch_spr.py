"""Fetch the SPRSound BioCAS 2022 training or inter-subject files.

Q. Zhang et al., SPRSound, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
The original filenames contain patient information. Keep the cache private.
"""

import argparse
import json
import re
import time
from contextlib import closing
from dataclasses import dataclass
from functools import partial
from hashlib import sha1, sha256
from http.client import HTTPException, HTTPSConnection
from pathlib import Path
from tempfile import NamedTemporaryFile

from .fetch import cache_verified

REPO = "SJTU-YONGFU-RESEARCH-GRP/SPRSound"
COMMIT = "bca1e51422a42a042441010081519610ef3845d0"
TREE = f"/repos/{REPO}/git/trees/{COMMIT}?recursive=1"
TREE_LIMIT = 20 * 1024**2
# SHA-256 of sorted path<TAB>size<TAB>Git blob ID<LF> lines for each cohort.
SELECTION_SHA256 = {
    "train": "e6cfba01a1414911ca2e03bf747895db0244dc12154e027a613a60cf117aa4a7",
    "inter": "d79b4cc3cfd2bfe41cb63bc311bf0e5a5b58f5303f2070309fc620e047e32489",
}
# SHA-256 of sorted path:sha256<LF> lines, including files with no events.
INTER_CONTENT_SHA256 = "2daa9c3937bce642ae9ba4d750db52394ae8626fb2e5ff355472296322b7419d"
CONTENT_SHA256 = {
    "train": "b4b7d84bb2a59a18648d2a4f7ee80eec3b617ae2fb911ecb8cdcb87c804b7fb4",
    "inter": INTER_CONTENT_SHA256,
}
STEM = re.compile(r"[0-9]{8}_[0-9]+(?:\.[0-9]+)?_[01]_p[1-4]_[0-9]+")


def _digest(lines) -> str:
    return sha256("".join(sorted(lines)).encode()).hexdigest()


@dataclass(frozen=True, repr=False)
class Blob:
    path: str
    size: int
    sha: str

    def verify(self, data: bytes) -> bytes:
        digest = sha1(f"blob {self.size}\0".encode() + data).hexdigest()
        if len(data) != self.size or digest != self.sha:
            raise ValueError("SPRSound size or Git blob mismatch")
        return data

    def read(self, directory: Path, retrieve=None) -> bytes:
        get = partial(retrieve, self) if retrieve else None
        try:
            return _cached(directory, "raw/" + self.path, self.size, self.verify, get)
        except OSError as exc:
            # Keep source filenames out of error logs, including concurrent writes.
            if exc.filename is not None:
                raise OSError(exc.errno, exc.strerror) from None
            raise


@dataclass(frozen=True, repr=False)
class Pair:
    stem: str
    wav: Blob
    annotation: Blob

    @property
    def patient(self) -> str:
        return self.stem.split("_", 1)[0]


@dataclass(frozen=True, repr=False)
class Cohort:
    rows: tuple[Pair, ...]
    content_sha256: str
    first_patient: int
    first_recording: int


def _catalog(data: bytes) -> dict[str, tuple[Pair, ...]]:
    """Identify both cohorts from metadata before opening any recording."""
    tree = json.loads(data)
    if (not isinstance(tree, dict) or tree.get("sha") != COMMIT
            or tree.get("truncated") is not False or not isinstance(tree.get("tree"), list)):
        raise ValueError("Wrong or incomplete SPRSound tree")
    train_wav, train_json, test_wav, inter_json, intra_json = {}, {}, {}, {}, {}
    folders = {
        "BioCAS2022/train2022_wav": (train_wav, ".wav"),
        "BioCAS2022/train2022_json": (train_json, ".json"),
        "BioCAS2022/test2022_wav": (test_wav, ".wav"),
        "BioCAS2022/test2022_json/inter_test_json": (inter_json, ".json"),
        "BioCAS2022/test2022_json/intra_test_json": (intra_json, ".json"),
    }
    for entry in tree["tree"]:
        path = entry.get("path") if isinstance(entry, dict) else None
        if not isinstance(path, str):
            raise ValueError("Malformed SPRSound tree entry")
        folder, _, name = path.rpartition("/")
        if folder not in folders:
            continue
        files, suffix = folders[folder]
        stem = name.removesuffix(suffix)
        size, sha = entry.get("size"), entry.get("sha")
        if (not name.endswith(suffix) or not STEM.fullmatch(stem) or stem in files
                or entry.get("type") != "blob" or entry.get("mode") != "100644"
                or type(size) is not int or size <= 0
                or not isinstance(sha, str) or not re.fullmatch("[0-9a-f]{40}", sha)):
            raise ValueError("Invalid or duplicate SPRSound file entry")
        files[stem] = Blob(path, size, sha)

    # The test WAV folder mixes subjects. Only the inter JSON stems select files.
    if (train_wav.keys() != train_json.keys() or inter_json.keys() & intra_json.keys()
            or test_wav.keys() != inter_json.keys() | intra_json.keys()):
        raise ValueError("Unpaired or ambiguous SPRSound recording")
    groups = {}
    cohorts = (("train", train_wav, train_json), ("inter", test_wav, inter_json))
    for split, waves, labels in cohorts:
        rows = tuple(Pair(s, waves[s], labels[s]) for s in sorted(labels))
        lines = [f"{b.path}\t{b.size}\t{b.sha}\n" for r in rows for b in (r.wav, r.annotation)]
        if not rows or _digest(lines) != SELECTION_SHA256[split]:
            raise ValueError(f"SPRSound {split} file list SHA-256 mismatch")
        groups[split] = rows
    train, inter = groups["train"], groups["inter"]
    if {r.patient for r in train} & {r.patient for r in inter}:
        raise ValueError("Shared SPRSound patient between train and inter")
    if len({r.wav.sha for r in train + inter}) != len(train) + len(inter):
        raise ValueError("Repeated SPRSound WAV within or between cohorts")
    return groups


def _get(conn: HTTPSConnection, target: str, limit: int, *, exact: bool = False) -> bytes:
    """Bound responses, retry transient failures and never follow redirects."""
    for attempt in range(5):
        delay = 2 ** attempt
        try:
            conn.request("GET", target, headers={"User-Agent": "wheeze-SPRSound"})
            with conn.getresponse() as response:
                if response.status == 200:
                    data = response.read(limit + 1)
                    if len(data) > limit:
                        raise ValueError("Oversized SPRSound response")
                    if exact and len(data) < limit:
                        raise OSError("Short SPRSound response")
                    return data
                if response.status not in (408, 429, 500, 502, 503, 504):
                    raise ValueError(f"Unexpected HTTP {response.status}")
                retry = response.getheader("Retry-After")
                if retry:
                    if not retry.isdecimal() or int(retry) > 120:
                        raise ValueError("Server requested a longer pause. Retry later.")
                    delay = max(delay, int(retry))
                raise OSError(f"HTTP {response.status}")
        except (OSError, HTTPException):
            conn.close()
            if attempt == 4:
                raise
            time.sleep(delay)


def _cache_path(directory: Path, name: str) -> Path:
    relative = Path(name)
    if (directory.parent.is_symlink() or directory.is_symlink() or relative.is_absolute()
            or ".." in relative.parts):
        raise ValueError("Unsafe SPRSound cache path")
    path = directory
    for part in relative.parts:
        path /= part
        if path.is_symlink():
            raise ValueError("Unexpected symlink in SPRSound cache")
    return path


def _cached(directory: Path, name: str, limit: int, verify, retrieve):
    """Read a verified file or publish one without overwriting existing data."""
    path = _cache_path(directory, name)
    if path.exists():
        if not path.is_file():
            raise ValueError("Expected a regular SPRSound file")
        with path.open("rb") as stream:
            data = stream.read(limit + 1)
        if len(data) > limit:
            raise ValueError("Oversized SPRSound cache file")
        return verify(data)
    if retrieve is None:
        raise FileNotFoundError("Incomplete SPRSound cache. Fetch the requested cohort first.")
    data = retrieve()
    result = verify(data)
    # A parent directory may have changed during a request or retry.
    path = _cache_path(directory, name)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(data)
        tmp.flush()
        cache_verified(Path(tmp.name), path)
    return result


def _tree() -> bytes:
    with closing(HTTPSConnection("api.github.com", timeout=45)) as conn:
        return _get(conn, TREE, TREE_LIMIT)


def verify_cohort(directory: Path, split: str, *, download: bool = False) -> Cohort:
    """Verify every file and the cohort digest before decoding any annotations."""
    if split not in ("train", "inter"):
        raise ValueError("Expected SPRSound split 'train' or 'inter'")
    expected = CONTENT_SHA256[split]
    if not re.fullmatch("[0-9a-f]{64}", expected or ""):
        raise ValueError(f"Missing pinned SPRSound {split} content SHA-256")
    groups = _cached(directory, "tree.json", TREE_LIMIT, _catalog, _tree if download else None)
    rows = groups[split]
    conn = None

    def retrieve(blob):
        nonlocal conn
        if conn is None:
            conn = HTTPSConnection("raw.githubusercontent.com", timeout=30)
        return _get(conn, f"/{REPO}/{COMMIT}/{blob.path}", blob.size, exact=True)

    lines = []
    try:
        for row in rows:
            for blob in (row.wav, row.annotation):
                data = blob.read(directory, retrieve if download else None)
                lines.append(f"{blob.path}:{sha256(data).hexdigest()}\n")
    finally:
        if conn is not None:
            conn.close()
    if _digest(lines) != expected:
        raise ValueError("SPRSound content SHA-256 mismatch")
    # Reserve all train indices, including recordings without events.
    prior = groups["train"] if split == "inter" else ()
    return Cohort(rows, expected, len({r.patient for r in prior}), len(prior))


def fetch(data_dir: Path, split: str = "train") -> None:
    cohort = verify_cohort(Path(data_dir) / "sprsound", split, download=True)
    print(f"Verified {len(cohort.rows)} SPRSound {split} pairs, SHA-256 {cohort.content_sha256}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m wheeze.fetch_spr", description=__doc__,
                                     allow_abbrev=False)
    parser.add_argument("--data-dir", type=Path, default=Path("data"),
                        help="Parent of the sprsound cache (default data)")
    parser.add_argument("--inter", action="store_true", help="Fetch only the inter-subject test")
    args = parser.parse_args()
    try:
        fetch(args.data_dir, "inter" if args.inter else "train")
    except (OSError, HTTPException, ValueError) as exc:
        # Filesystem exceptions may contain the original patient-bearing filenames.
        message = exc.strerror if isinstance(exc, OSError) and exc.filename else str(exc)
        parser.exit(1, f"SPRSound fetch failed: {message}\n")


if __name__ == "__main__":
    main()
