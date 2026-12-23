"""Select the SPRSound BioCAS 2023-2025 test releases from pinned tree metadata.

The original filenames contain patient information. Errors name only a year or folder.
"""

import json
import re

from wheeze.fetch_spr import Blob, Pair, _catalog, _digest

YEARS = (2023, 2024, 2025)
# Total pairs, pairs without a patient ID, unique patients among the retained pairs.
COUNTS = {2023: (871, 47, 92), 2024: (1704, 106, 323), 2025: (1309, 237, 161)}
# SHA-256 of sorted path<TAB>size<TAB>Git blob ID<LF> lines for each year, including
# files without a patient ID. An empty pin always fails.
SELECTION_SHA256 = {
    2023: "e0ef7769f3ea69adb8ce20f1c86c6d3b897a9aa0c68ecd3d6e4d2abc135ec928",
    2024: "e062427166d62ae74606ab7a87d4f7a5a7e4b1975b40102a33b35fc1f9628aa6",
    2025: "ebe7729994151b0a729debd95173cf196ed9bfe4be958a5b9527f045ec86988e",
}
PRIOR_SHA256 = "2acc74df4a8dd39cad80e865e4f6913d7de02abde703d9151440afe816191a8f"
STEM = re.compile(r"(?:[0-9]{6,9})?_[0-9]+(?:\.[0-9]+)?_[01]_p[1-8]_[0-9]+")
WAV_2022 = ("BioCAS2022/train2022_wav", "BioCAS2022/test2022_wav")


def _files(data: bytes) -> dict[str, dict[str, Blob]]:
    """Validate everything below the 2022 WAV folders and the later annual folders."""
    later = (f"BioCAS{year}/test{year}_{kind}" for year in YEARS for kind in ("wav", "json"))
    folders = {folder: {} for folder in (*WAV_2022, *later)}
    for entry in json.loads(data)["tree"]:
        path = entry["path"]
        parts = path.split("/", 2)
        folder = "/".join(parts[:2])
        if len(parts) < 3 or folder not in folders:
            continue
        # A nested path keeps its slash here, so STEM rejects it.
        name, files = parts[2], folders[folder]
        suffix = "." + folder.rpartition("_")[2]
        stem = name.removesuffix(suffix)
        size, sha = entry.get("size"), entry.get("sha")
        if (not name.endswith(suffix) or not STEM.fullmatch(stem) or stem in files
                or entry.get("type") != "blob" or entry.get("mode") != "100644"
                or type(size) is not int or size <= 0
                or not isinstance(sha, str) or not re.fullmatch("[0-9a-f]{40}", sha)):
            raise ValueError(f"Invalid or duplicate SPRSound file entry in {folder}")
        files[stem] = Blob(path, size, sha)
    return folders


def _select(year: int, waves: dict[str, Blob], labels: dict[str, Blob]) -> tuple[Pair, ...]:
    """Check the complete release, then drop only the pairs without a patient ID."""
    if waves.keys() != labels.keys():
        raise ValueError(f"Unpaired SPRSound {year} recording")
    pairs = [Pair(stem, waves[stem], labels[stem]) for stem in sorted(waves)]
    rows = tuple(row for row in pairs if row.patient)
    if (len(pairs), len(pairs) - len(rows), len({r.patient for r in rows})) != COUNTS[year]:
        raise ValueError(f"Unexpected SPRSound {year} counts")
    if not re.fullmatch("[0-9a-f]{64}", SELECTION_SHA256[year]):
        raise ValueError(f"Missing pinned SPRSound {year} file list SHA-256")
    lines = [f"{b.path}\t{b.size}\t{b.sha}\n" for r in pairs for b in (r.wav, r.annotation)]
    if _digest(lines) != SELECTION_SHA256[year]:
        raise ValueError(f"SPRSound {year} file list SHA-256 mismatch")
    return rows


def catalog(data: bytes) -> dict[int, tuple[Pair, ...]]:
    """Return each year's identifiable pairs, sorted by stem and disjoint from 2022."""
    _catalog(data)  # Checks the commit, the tree shape and the pinned 2022 cohorts.
    folders = _files(data)
    # The intra-subject test files count as 2022 data. They contain a repeated WAV,
    # so only later releases must be free of repeats.
    prior = [item for folder in WAV_2022 for item in folders[folder].items()]
    if _digest([f"{b.path}\t{b.size}\t{b.sha}\n" for _, b in prior]) != PRIOR_SHA256:
        raise ValueError("SPRSound 2022 WAV list SHA-256 mismatch")
    seen_patients = {int(stem.split("_", 1)[0]) for stem, _ in prior}
    seen_waves = {wav.sha for _, wav in prior}
    result = {}
    for year in YEARS:
        base = f"BioCAS{year}/test{year}_"
        rows = _select(year, folders[base + "wav"], folders[base + "json"])
        raw = {row.patient for row in rows}
        # Equal raw IDs are also equal as integers, so one comparison covers both forms.
        patients = {int(patient) for patient in raw}
        if len(patients) != len(raw):
            raise ValueError(f"Ambiguous SPRSound patient ID within {year}")
        if patients & seen_patients:
            raise ValueError(f"Shared SPRSound patient between {year} and an earlier release")
        waves = {row.wav.sha for row in rows}
        if len(waves) != len(rows) or waves & seen_waves:
            raise ValueError(f"Repeated SPRSound WAV within {year} or from an earlier release")
        seen_patients |= patients
        seen_waves |= waves
        result[year] = rows
    return result
