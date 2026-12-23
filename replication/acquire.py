"""Verify the three event test releases, retrieving missing pairs only on request."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.client import HTTPSConnection

from wheeze import fetch_spr as source

from .catalog import catalog


def _check(directory, rows, download):
    """One connection per worker. Never request an excluded or unpaired file."""
    def worker(batch):
        conn = None

        def retrieve(blob):
            nonlocal conn
            if conn is None:
                conn = HTTPSConnection("raw.githubusercontent.com", timeout=30)
            return source._get(conn, f"/{source.REPO}/{source.COMMIT}/{blob.path}",
                               blob.size, exact=True)

        try:
            lines = []
            for pair in batch:
                for blob in (pair.wav, pair.annotation):
                    data = blob.read(directory, retrieve if download else None)
                    lines.append(f"{blob.path}:{sha256(data).hexdigest()}\n")
            return lines
        finally:
            if conn is not None:
                conn.close()

    if not download:
        return source._digest(worker(rows))
    # Limit requests in flight. Each path has exactly one writer.
    with ThreadPoolExecutor(max_workers=3) as pool:
        batches = pool.map(worker, [rows[i::3] for i in range(3)])
        return source._digest(line for batch in batches for line in batch)


def verify(directory, *, download=False):
    """Catalog metadata is already present from the 2022 training download."""
    groups = source._cached(directory, "tree.json", source.TREE_LIMIT, catalog, None)
    digests = {}
    for year, pairs in groups.items():
        print(f"Checking {len(pairs):,} pairs from {year} ...", flush=True)
        digests[str(year)] = _check(directory, pairs, download)
    return groups, digests
