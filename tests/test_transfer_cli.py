"""Check the transfer command's output modes and failures without data, GPUs or networks."""

import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from tests.test_data import SPLIT, STEMS, archive
from wheeze import transfer
from wheeze.fetch import ARCHIVE, SPLIT as SPLIT_SOURCE


class TransferCommandTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.dir / SPLIT_SOURCE.name).write_text(SPLIT, encoding="utf-8")
        with archive(STEMS) as zf:
            (self.dir / ARCHIVE.name).write_bytes(zf.fp.getvalue())
        self.verify = self.enterContext(patch("wheeze.fetch.Source.verify"))
        self.read = self.enterContext(patch("wheeze.auxiliary.read_steth", return_value="raw"))
        self.prepare = self.enterContext(patch("wheeze.joint.prepare", return_value="prepared"))

    def invoke(self, *flags, run=None):
        out, err = StringIO(), StringIO()
        argv = ["transfer", "--data-dir", str(self.dir), "--output-dir", str(self.dir / "out"),
                "--device", "cpu", *flags]
        with patch.object(sys, "argv", argv), redirect_stdout(out), redirect_stderr(err):
            if run is None:
                run = patch("wheeze.transfer.run", return_value=({"validation": {}}, None))
            with run as mocked:
                try:
                    transfer.main()
                    code = None
                except SystemExit as exc:
                    code = exc.code
        return out.getvalue(), err.getvalue(), code, mocked

    def test_validation_only_prints_one_json_document_with_provenance(self):
        def progress(*args, **kwargs):
            print("Training progress")
            return {"validation": {"average_precision": 0.5}}, None

        out, err, code, run = self.invoke(
            "--validation-only", run=patch("wheeze.transfer.run", side_effect=progress))
        result = json.loads(out)
        self.assertIsNone(code)
        self.assertIn("Training progress", err)
        self.assertEqual(result["validation"], {"average_precision": 0.5})
        self.assertEqual(result["provenance"]["device"], "cpu")
        self.assertEqual(result["provenance"]["torch_threads"], 4)
        self.assertEqual(result["provenance"]["auxiliary"]["dataset"],
                         "HF_Lung_V1 stethoscope subset of train.7z")
        self.assertTrue(run.call_args.kwargs["validation_only"])
        self.assertEqual(self.read.call_args.args, (self.dir / "hf-lung" / "train",))
        self.assertFalse((self.dir / "out").exists())

    def test_stress_test_writes_only_the_stress_report(self):
        out, _, code, run = self.invoke("--stress-test")
        self.assertIsNone(code)
        self.assertTrue(run.call_args.kwargs["stress"])
        self.assertEqual([p.name for p in (self.dir / "out").iterdir()], ["transfer_stress.json"])
        saved = json.loads((self.dir / "out" / "transfer_stress.json").read_text())
        self.assertEqual(saved["provenance"]["device"], "cpu")
        self.assertIn("No test recordings were evaluated", out)

    def test_expected_selection_is_forwarded(self):
        *_, run = self.invoke("--validation-only", "--expect-selection", "abc")
        self.assertEqual(run.call_args.kwargs["expected_selection"], "abc")
        *_, run = self.invoke("--validation-only")
        self.assertIsNone(run.call_args.kwargs["expected_selection"])

    def test_missing_primary_warns_about_an_outdated_figure(self):
        path = self.dir / "out" / "transfer.svg"
        path.parent.mkdir()
        path.write_text("old result")
        report = dict(primary=None, previous=None, strict=None, high_precision=None,
                      goal={"met": False, "previous_counts_reproduced": True})
        _, err, code, _ = self.invoke(run=patch("wheeze.transfer.run", return_value=(report, None)))
        self.assertIsNone(code)
        self.assertIn("earlier run", err)
        self.assertEqual(path.read_text(), "old result")

    def test_selection_mismatch_stops_before_test_data_and_writes_nothing(self):
        train = SimpleNamespace(signals=[], stems=[], describe=lambda: {})
        for name, value in (("read_cycles", train), ("detector.transform", "inputs"),
                            ("evidence.quiet_rates", "quiet")):
            self.enterContext(patch(f"wheeze.transfer.{name}", return_value=value))
        self.enterContext(patch("wheeze.transfer.transfer_validation.validate",
                                return_value=({"selection_sha256": "actual"}, [], [])))
        out, err, code, _ = self.invoke("--expect-selection", "expected",
                                        run=patch("wheeze.transfer.run", wraps=transfer.run))
        self.assertIn("Evaluation stopped: Training selection differs", code)
        self.assertIn("Test data unopened", code)
        self.assertEqual(out, "")
        self.assertFalse((self.dir / "out").exists())

    def test_auxiliary_failures_are_friendly(self):
        for target, error in (("read", OSError("missing folder")), ("prepare", ValueError("bad audio"))):
            with self.subTest(target=target):
                getattr(self, target).side_effect = error
                _, _, code, run = self.invoke("--validation-only")
                self.assertIn(f"Cannot prepare HF_Lung_V1: {error}", code)
                self.assertIn("README", code)
                run.assert_not_called()
                getattr(self, target).side_effect = None

    def test_missing_primary_input_exits_before_reading_auxiliary(self):
        self.verify.side_effect = OSError("no such file")
        out, err, code, run = self.invoke("--validation-only")
        self.assertEqual(code, 1)
        self.assertIn("Cannot verify dataset: no such file", err)
        self.assertIn("README", err)
        self.assertEqual(out, "")
        self.read.assert_not_called()
        run.assert_not_called()
