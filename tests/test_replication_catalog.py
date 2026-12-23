import json
import unittest
from hashlib import sha1, sha256
from unittest.mock import patch

from replication import catalog as module
from wheeze.fetch_spr import Pair

# All stems are synthetic.
TRAIN = "BioCAS2022/train2022_wav/10000001_1.0_0_p1_1.wav"
INTRA = "BioCAS2022/test2022_wav/10000001_1.0_0_p2_2.wav"
INTER = "BioCAS2022/test2022_wav/10000002_2.5_1_p3_3.wav"
STEMS = {
    2023: ("200002_5.5_1_p8_12", "00200001_5_0_p1_2", "00200001_5_0_p1_1", "_4.0_1_p5_9"),
    2024: ("300000001_0.3_0_p7_1", "_4.0_1_p5_9"),
    2025: ("40000001_12.25_1_p6_1",),
}
COUNTS = {2023: (4, 1, 2), 2024: (2, 1, 1), 2025: (1, 0, 1)}


def path(year, stem, kind="wav"):
    return f"BioCAS{year}/test{year}_{kind}/{stem}.{kind}"


def blob(name, **changes):
    return {"path": name, "type": "blob", "mode": "100644", "size": 10,
            "sha": sha1(name.encode()).hexdigest()} | changes


def add(tree, year, stem, **wav):
    tree[path(year, stem)] = blob(path(year, stem), **wav)
    tree[path(year, stem, "json")] = blob(path(year, stem, "json"))


def pins(entries):
    result = {}
    for year in module.YEARS:
        lines = sorted(f"{e['path']}\t{e['size']}\t{e['sha']}\n" for e in entries
                       if e["path"].startswith(f"BioCAS{year}/test{year}_") and e["type"] == "blob")
        result[year] = sha256("".join(lines).encode()).hexdigest()
    return result


class CatalogTest(unittest.TestCase):
    def setUp(self):
        self.tree = {name: blob(name) for name in (TRAIN, INTRA, INTER)}
        for year, stems in STEMS.items():
            for stem in stems:
                add(self.tree, year, stem)

    def load(self, *, extra=(), counts=None, digests=None, prior=None):
        entries = [*self.tree.values(), *extra]
        data = json.dumps({"tree": entries}).encode()
        earlier = sorted(f"{e['path']}\t{e['size']}\t{e['sha']}\n" for e in entries
                         if e["path"].startswith("BioCAS2022/") and e["path"].endswith(".wav"))
        with (patch.object(module, "_catalog") as base,
              patch.object(module, "PRIOR_SHA256", prior or sha256("".join(earlier).encode()).hexdigest()),
              patch.object(module, "COUNTS", COUNTS | (counts or {})),
              patch.object(module, "SELECTION_SHA256", pins(entries) | (digests or {}))):
            result = module.catalog(data)
        base.assert_called_once_with(data)
        return result

    def rejects(self, message, **options):
        with self.assertRaisesRegex(ValueError, message) as caught:
            self.load(**options)
        for name in [*self.tree, *(e["path"] for e in options.get("extra", ()))]:
            stem = name.rpartition("/")[2]
            self.assertNotIn(stem, str(caught.exception))
            if patient := stem.split("_", 1)[0]:
                self.assertNotIn(patient, str(caught.exception))

    def test_selects_sorted_identifiable_pairs(self):
        extra = [{"path": "BioCAS2023/test2023_wav", "type": "tree"}, blob("README.md"),
                 blob("BioCAS2023/notes.txt")]
        result = self.load(extra=extra)
        self.assertEqual(tuple(result), module.YEARS)
        for year, rows in result.items():
            self.assertIsInstance(rows, tuple)
            self.assertEqual([r.stem for r in rows],
                             sorted(s for s in STEMS[year] if not s.startswith("_")))
            for row in rows:
                self.assertIsInstance(row, Pair)
                self.assertEqual(row.wav.path, path(year, row.stem))
                self.assertEqual(row.annotation.path, path(year, row.stem, "json"))
                self.assertNotIn(row.patient, repr(result))

    def test_base_catalog_runs_first(self):
        with self.assertRaisesRegex(ValueError, "Wrong or incomplete SPRSound tree"):
            module.catalog(b"{}")

    def test_expected_counts(self):
        self.assertEqual(module.COUNTS, {2023: (871, 47, 92), 2024: (1704, 106, 323),
                                         2025: (1309, 237, 161)})

    def test_rejects_invalid_entries(self):
        name = path(2023, STEMS[2023][0])
        good = self.tree[name]
        for change in ({"mode": "100755"}, {"mode": "120000"}, {"type": "tree"}, {"size": 0},
                       {"size": True}, {"size": "10"}, {"size": None}, {"sha": "A" * 40},
                       {"sha": "a" * 39}, {"sha": "a" * 40 + "\n"}, {"sha": None}):
            with self.subTest(change=change):
                self.tree[name] = good | change
                self.rejects("Invalid or duplicate")

    def test_rejects_stray_names(self):
        for name in ("50000_1_0_p1_1.wav", "5000000001_1_0_p1_1.wav", "500001_1._0_p1_1.wav",
                     "500001_1_2_p1_1.wav", "500001_1_0_p9_1.wav", "500001_1_0_p1_x.wav",
                     "500001_1_0_p1_1.WAV", "500001_1_0_p1_1.json", "50000\u0661_1_0_p1_1.wav",
                     "500001_1_0_p1_1\n.wav", "nested/500001_1_0_p1_1.wav", "notes.txt", ""):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "Invalid or duplicate"):
                    self.load(extra=[blob("BioCAS2024/test2024_wav/" + name)])

    def test_rejects_duplicate_entry(self):
        self.rejects("Invalid or duplicate", extra=[blob(path(2024, STEMS[2024][0]))])

    def test_pairing_includes_files_without_patient(self):
        for stem in STEMS[2023]:
            for kind in ("wav", "json"):
                with self.subTest(stem=stem, kind=kind):
                    removed = self.tree.pop(path(2023, stem, kind))
                    self.rejects("Unpaired SPRSound 2023")
                    self.tree[removed["path"]] = removed

    def test_rejects_wrong_counts(self):
        for wrong in ((5, 1, 2), (4, 0, 2), (4, 1, 3)):
            with self.subTest(wrong=wrong):
                self.rejects("Unexpected SPRSound 2023 counts", counts={2023: wrong})

    def test_pins_every_file(self):
        self.rejects("2022 WAV list SHA-256 mismatch", prior="f" * 64)
        original = pins(self.tree.values())
        for stem in STEMS[2023]:
            for kind in ("wav", "json"):
                with self.subTest(stem=stem, kind=kind):
                    name = path(2023, stem, kind)
                    good = self.tree[name]
                    self.tree[name] = good | {"size": 11}
                    self.rejects("2023 file list SHA-256 mismatch", digests=original)
                    self.tree[name] = good

    def test_empty_pin_fails(self):
        for year in module.YEARS:
            with self.subTest(year=year):
                self.rejects(f"Missing pinned SPRSound {year}", digests={year: ""})

    def test_rejects_shared_patients(self):
        # Inter, raw 2023, unpadded 2023 and padded 2024 IDs, all reused in 2025.
        for patient in ("10000001", "10000002", "010000002", "200002", "200001", "0200002",
                        "300000001"):
            with self.subTest(patient=patient):
                before = dict(self.tree)
                add(self.tree, 2025, f"{patient}_1_0_p1_1")
                self.rejects("Shared SPRSound patient between 2025", counts={2025: (2, 0, 2)})
                self.tree = before

    def test_rejects_ambiguous_patient_within_year(self):
        add(self.tree, 2023, "200001_5_0_p1_3")
        self.rejects("Ambiguous SPRSound patient ID within 2023", counts={2023: (5, 1, 3)})

    def test_rejects_repeated_waves(self):
        sources = (TRAIN, INTRA, INTER, path(2023, STEMS[2023][0]), path(2025, STEMS[2025][0]))
        for source in sources:
            with self.subTest(source=source):
                before = dict(self.tree)
                add(self.tree, 2025, "40000002_1_0_p1_1", sha=self.tree[source]["sha"])
                self.rejects("Repeated SPRSound WAV within 2025", counts={2025: (2, 0, 2)})
                self.tree = before

    def test_allows_repeats_outside_included_records(self):
        self.tree[INTRA]["sha"] = self.tree[TRAIN]["sha"]
        self.tree[path(2024, "_4.0_1_p5_9")]["sha"] = self.tree[TRAIN]["sha"]
        self.assertEqual(len(self.load()[2024]), 1)


if __name__ == "__main__":
    unittest.main()
