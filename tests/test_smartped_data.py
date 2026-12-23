"""Synthetic archives test both header anomalies, the label join and all five folds."""

import io
import json
import struct
import tempfile
import unittest
import wave
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from smartped import data, experiment, fetch, model, record, sheet

SPECS = ("8000", "1", "1600", ".2")


def payload(seed, delta):
    """Synthetic signed PCM with the same length discrepancy as the published headers."""
    stream = io.BytesIO()
    pcm = np.random.default_rng(seed).integers(-5000, 5000, 1600, dtype="<i2").tobytes()
    with wave.open(stream, "wb") as output:
        output.setparams((1, 2, 8000, 0, "NONE", ""))
        output.writeframes(pcm)
    raw = bytearray(stream.getvalue())
    if delta < 0:
        raw.extend(bytes(-delta))
    elif delta > 0:
        struct.pack_into("<I", raw, 4, len(raw) - 8 + delta)
        struct.pack_into("<I", raw, 40, len(pcm) + delta)
    return raw, pcm


class InputTests(unittest.TestCase):
    def test_published_length_cases(self):
        for delta in (44, -44):
            raw, pcm = payload(42, delta)
            self.assertEqual(data._decode(raw, SPECS), (pcm, 8000, delta))
            for spec in [(4000, 1, 1600, .2), (8000, 2, 1600, .2),
                         (8000, 1, 1601, .2), (8000, 1, 1600, .21)]:
                with self.assertRaises(ValueError):
                    data._decode(raw, spec)

    def test_other_header_anomalies_fail_closed(self):
        good, _ = payload(4, -44)
        twice = good[:44] + good[:-44]
        mismatch = bytearray(good)
        mismatch[4] ^= 2
        for raw in (good[:30], good[:-1], good[1:], payload(4, 42)[0], good + bytes(44),
                    twice, mismatch):
            with self.assertRaises(ValueError):
                data._decode(raw, SPECS)

    def test_modified_file_is_rejected_before_parsing(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "smart-ped").mkdir()
            (root / "smart-ped" / fetch.SPLIT.name).write_bytes(b"wrong")
            with patch.object(sheet, "rows") as read, self.assertRaisesRegex(ValueError, "SHA-256"):
                data.load(root)
            read.assert_not_called()


class StudyTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.children = [f"synthetic{i}" for i in range(25)]
        self.index = [{"A": "ID", "B": "File_name", "J": "ASWz"}]
        self.specs = [dict(zip("ACDEF", ("file_name", "samplerate", "channels",
                                        "samples", "duration_sec")))]
        self.pages = {"recordings_metadata": self.index, "audio_metadata": self.specs}
        self.folds = [f"Fold_{k + 1}" for k in range(5)]
        for k, name in enumerate(self.folds):
            held = self.children[k::5]
            rows = [{"A": p} for p in self.children if p not in held]
            for i, child in enumerate(held):
                rows[i]["B"] = child
            self.pages[name] = [{"A": "Train_IDs", "B": "Test_IDs"}, *rows]
        for j in range(50):
            name = f"mock{j}.wav"
            self.index.append({"A": self.children[j // 2], "B": name, "J": str(j % 2)})
            self.specs.insert(1, dict(zip("ACDEF", (name, *SPECS))))
        self.archive()
        self.enterContext(patch.object(fetch, "cache", return_value=self.root))
        self.enterContext(patch.object(sheet, "rows", side_effect=lambda _, name: self.pages[name]))
        self.enterContext(patch.object(sheet, "sheets", return_value=self.folds))
        self.enterContext(patch.object(data, "FOLDS", ((5, 10),) * 5))
        self.enterContext(patch.object(data, "HEADER_COUNTS", {44: 25, -44: 25}))

    def archive(self, *, omit=False, duplicate=False, different_folder=False):
        with ZipFile(self.root / fetch.AUDIO.name, "w") as out:
            out.writestr("__MACOSX/extra", b"")
            out.writestr("folder/._aux.wav", b"")
            for j, row in reversed(list(enumerate(self.index[1:]))):
                if omit and j == 0:
                    continue
                p = "other" if different_folder and j == 0 else row["A"]
                seed = 0 if duplicate and j == 2 else j
                out.writestr(f"{p}/{row['B']}", payload(seed, 44 if j % 2 else -44)[0])

    def test_preflight_only_and_stable_order(self):
        with patch.object(data.tracks, "features") as extractor:
            rows = data.load(self.root, check_only=True)
        extractor.assert_not_called()
        self.assertIsNone(rows.x)
        np.testing.assert_array_equal(rows.fold, np.repeat(np.arange(25) % 5 + 1, 2))
        np.testing.assert_array_equal(rows.y, np.arange(50) % 2)
        self.assertEqual(len(set(rows.patient)), 25)

    def test_corrupt_joins_and_cross_patient_duplicates(self):
        for key, message in (("omit", "Missing"), ("different_folder", "folder"),
                             ("duplicate", "Duplicate waveform")):
            self.archive(**{key: True})
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, message):
                data.load(self.root, check_only=True)

    def test_split_leakage_and_missing_coverage(self):
        page = self.pages["Fold_1"]
        for column, replacement in (("A", page[1]["B"]), ("B", page[2]["B"]), ("B", "unknown")):
            original = page[1][column]
            page[1][column] = replacement
            with self.assertRaisesRegex(ValueError, "patient split"):
                data.load(self.root, check_only=True)
            page[1][column] = original
        self.pages["Fold_1"] = self.pages["Fold_2"]
        with self.assertRaisesRegex(ValueError, "patient split"):
            data.load(self.root, check_only=True)

    def test_binary_labels_and_exact_join(self):
        for row, key, value in ((self.index[1], "J", "2"), (self.index[1], "J", ""),
                                (self.index[1], "B", self.index[2]["B"]),
                                (self.specs[1], "A", "extra")):
            original = row[key]
            row[key] = value
            with self.assertRaisesRegex(ValueError, "metadata|one-to-one"):
                data.load(self.root, check_only=True)
            row[key] = original

    def test_lock_and_complete_synthetic_study(self):
        destination = self.root / "results"
        expected = record.fingerprint()
        with patch.object(data, "load") as read, self.assertRaisesRegex(ValueError, "fingerprint"):
            experiment.run(self.root, destination, "bad")
        read.assert_not_called()
        with patch.object(model, "TREES", 12), redirect_stdout(io.StringIO()):
            experiment.run(self.root, destination, expected)
        text = (destination / "smartped.json").read_text()
        self.assertNotIn("mock", text)
        self.assertNotIn("synthetic", text)
        report = json.loads(text)
        self.assertEqual(report["plan_sha256"], expected)
        self.assertEqual([f["recordings"] for f in report["folds"]], [10] * 5)
        self.assertEqual(report["cohort"]["positives"], 25)
        self.assertEqual(len(report["predictions_sha256"]), 64)
        with self.assertRaises(FileExistsError):
            experiment.run(self.root, destination, expected)
