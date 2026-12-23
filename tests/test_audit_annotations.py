"""Verify the optional event audit with fake training annotations only."""

import hashlib
import unittest
from unittest.mock import patch

from examples import audit_annotations as events
from tests.test_data import SPLIT, STEMS, archive
from wheeze import events as source_files
from wheeze.data import ROOT


class AnnotationAuditTests(unittest.TestCase):
    def test_only_training_files_follow_official_names_and_boundary_convention(self):
        # Only 902 stays in training. One event spans the boundary at 1 s.
        # A crackle ending at 0.5 s belongs only to the first cycle.
        content = b"0.90 1.10 wheeze\n0.01 0.50 crackle\n"
        line = f"{hashlib.sha256(content).hexdigest()}  {STEMS[2]}.txt\n"
        digest = hashlib.sha256(line.encode()).hexdigest()
        split = SPLIT.replace(STEMS[2], STEMS[2].replace("Meditron", "Other")) + "\n"
        with (
            archive(STEMS) as source,
            patch.object(source_files, "_fetch", return_value=content) as download,
            patch.object(source_files, "MANIFEST", digest),
            patch.object(source, "read", wraps=source.read) as read,
        ):
            report = events.audit(source, split, download=True)
        download.assert_called_once_with("902_1b1_Ar_sc_Other_events.txt")
        read.assert_called_once_with(ROOT + STEMS[2] + ".txt")
        self.assertEqual(report["cycles"], 4)
        self.assertEqual(report["wheeze"]["disagreements"], 2)
        self.assertEqual(report["wheeze"]["flag_only"], 1)
        self.assertEqual(report["wheeze"]["event_only"], 1)
        self.assertEqual(report["crackle"]["disagreements"], 3)
        self.assertEqual(report["crackle"]["events"], 1)

    def test_changed_event_bytes_stop_the_audit(self):
        with archive(STEMS) as source, patch.object(source_files, "_fetch", return_value=b""):
            with self.assertRaisesRegex(ValueError, "manifest mismatch"):
                events.audit(source, SPLIT, download=True)

    def test_empty_files_and_invalid_intervals(self):
        self.assertEqual(list(events._events(b"\n")), [])
        for line in (b"0 0 wheeze", b"1 2 unknown", b"1 inf wheeze", b"-1 2 crackle"):
            with self.subTest(row=line), self.assertRaises(ValueError):
                list(events._events(line))
