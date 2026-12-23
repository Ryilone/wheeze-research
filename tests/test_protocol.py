"""A frozen plan must bind the choices, code, source and exact test acquisition."""

import json
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from wheeze import protocol


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name in ("wheeze", "docs", "examples"):
            (self.root / name).mkdir()
        for path in ("wheeze/example.py", "docs/confirmation-plan.md", "requirements.txt",
                     "examples/freeze_plan.py", "examples/audit_sources.py", "examples/audit_transfer.py"):
            (self.root / path).write_text("fixture\n")
        self.fetcher = self.root / "wheeze/fetch_spr.py"
        self.fetcher.write_text("INTER_CONTENT_SHA256 = None\n")
        self.content = "9" * 64
        validation = {
            "transfer_selection_sha256": "f" * 64,
            "cutoffs": {"primary": -1, "phase": 0.6}, "sprsound_cutoffs": {"strict": None},
            "criteria": {"minimum_pooled_accuracy": 0.78},
        }
        validation["selection_sha256"] = protocol.sha256(protocol.canonical(validation))
        self.training = {
            "validation": validation, "icbhi_train": {}, "sprsound_train": {},
            "timing_disagreements": {}, "hf_lung": {}, "sprsound_for_icbhi_reference": {},
            "split": {"final_shared_patients": 0},
            "provenance": {"sprsound": {"commit": "test", "file_lists_sha256": {"inter": "a" * 64}}},
        }
        self.plan = protocol.render(self.training, self.root)
        self.receipt = {
            "content_sha256": self.content,
            "protocol_sha256": protocol.sha256(self.plan),
            "commit": "test", "metadata_sha256": protocol.ACQUISITION_METADATA_SHA256,
            "selection_sha256": "a" * 64, "split": "inter",
        }
        self.evaluation = {**deepcopy(self.training), "sprsound": {"content_sha256": self.content}}

    def check(self):
        protocol.check(self.training, self.plan, self.receipt, self.evaluation, self.root)

    def pin(self, value):
        self.fetcher.write_text(f'INTER_CONTENT_SHA256 = "{value}"\n')

    def test_cli_emits_exact_plan_and_separate_replay_arguments(self):
        path = self.root / "training.json"
        path.write_text(json.dumps(self.training))
        result = subprocess.run(
            [sys.executable, "-B", "-S", "-m", "examples.freeze_plan", str(path)],
            capture_output=True, check=True,
        )
        self.assertEqual(result.stdout, protocol.render(self.training))
        self.assertEqual(result.stderr.decode().split(), [
            "--expect-plan", protocol.sha256(result.stdout),
            "--expect-selection", self.training["validation"]["selection_sha256"],
        ])

    def test_pin_and_stress_results_leave_original_plan_intact(self):
        with self.assertRaisesRegex(ValueError, "pinned checksum"):
            self.check()
        self.pin(self.content)
        self.check()
        self.training["stress_test"] = {"outer_folds": []}
        self.assertEqual(self.plan, protocol.render(self.training, self.root))
        self.assertEqual(self.plan, protocol.render(json.loads(json.dumps(self.training)), self.root))
        self.check()
        self.pin("a" * 64)
        with self.assertRaisesRegex(ValueError, "pinned checksum"):
            self.check()

    def test_tampered_choices_test_fields_and_patient_overlap(self):
        with self.assertRaisesRegex(ValueError, "training-only"):
            protocol.build(self.evaluation, self.root)
        self.training["split"]["final_shared_patients"] = 1
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            protocol.build(self.training, self.root)
        self.training["validation"]["cutoffs"]["primary"] = -2
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            protocol.build(self.training, self.root)

    def test_extra_code_changes_and_duplicate_pin_rejected(self):
        self.pin(self.content)
        for name in ("wheeze/new.py", "examples/audit_transfer.py", "docs/confirmation-plan.md",
                     "wheeze/fetch_spr.py", "requirements.txt"):
            path = self.root / name
            original = path.read_bytes() if path.exists() else None
            path.write_bytes((original or b"") + b"# changed\n")
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "source files"):
                self.check()
            if original is None:
                path.unlink()
            else:
                path.write_bytes(original)
        self.fetcher.write_bytes(self.fetcher.read_bytes() * 2)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            self.check()

    def test_every_receipt_field_and_all_shared_metadata_are_checked(self):
        self.pin(self.content)
        for name in self.receipt:
            saved, self.receipt[name] = self.receipt[name], "changed"
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "receipt"):
                self.check()
            self.receipt[name] = saved
        for name in protocol.SHARED:
            saved, self.evaluation[name] = self.evaluation[name], None
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "differs"):
                self.check()
            self.evaluation[name] = saved
