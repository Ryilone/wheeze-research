"""Check annotation permissions and integrity with a fabricated training split."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tests.test_data import STEMS, SPLIT
from wheeze import events


class EventFileTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.directory = self.root / "events"
        self.path = self.directory / (STEMS[2] + "_events.txt")
        self.data = b"0 0.5 wheeze\n"
        line = f"{hashlib.sha256(self.data).hexdigest()}  {STEMS[2]}.txt\n"
        self.enterContext(patch.object(events, "MANIFEST", hashlib.sha256(line.encode()).hexdigest()))
        self.fetch = self.enterContext(patch.object(events, "_fetch", return_value=self.data))

    def test_rejects_test_rows_including_reassigned_patients_before_io(self):
        for rows in ([STEMS[0]], [STEMS[3]], STEMS, [], [STEMS[2]] * 2):
            with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, "repaired"):
                events.training_files(rows, SPLIT, self.directory, download=True)
        self.fetch.assert_not_called()
        self.assertFalse(self.directory.exists())

    def test_offline_never_initiates_a_download(self):
        with self.assertRaisesRegex(ValueError, "offline"):
            events.training_files([STEMS[2]], SPLIT)
        with self.assertRaises(FileNotFoundError):
            events.training_files([STEMS[2]], SPLIT, self.directory)
        self.fetch.assert_not_called()

    def test_repeat_download_reuses_verified_cache_and_offline_reads(self):
        for download in (True, True, False):
            self.assertEqual(events.training_files(
                [STEMS[2]], SPLIT, self.directory, download=download
            ), [self.data])
        self.fetch.assert_called_once_with(self.path.name)
        self.assertEqual(self.path.read_bytes(), self.data)
        self.path.write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "manifest"):
            events.training_files([STEMS[2]], SPLIT, self.directory, download=True)
        self.assertEqual(self.path.read_bytes(), b"damaged")

    def test_rejects_link_and_changed_cache(self):
        self.directory.mkdir()
        self.path.symlink_to(self.root / "elsewhere")
        with self.assertRaisesRegex(ValueError, "symlink"):
            events.training_files([STEMS[2]], SPLIT, self.directory, download=True)
        self.fetch.assert_not_called()
        self.path.unlink()

        def concurrent(name):
            self.path.write_bytes(b"changed")
            return self.data

        self.fetch.side_effect = concurrent
        with self.assertRaisesRegex(ValueError, "changed"):
            events.training_files([STEMS[2]], SPLIT, self.directory, download=True)
        self.assertEqual(self.path.read_bytes(), b"changed")
