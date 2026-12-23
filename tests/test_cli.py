"""Check the local CLI without opening ICBHI or using an accelerator."""

import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import torch

from tests.test_data import SPLIT, STEMS, archive
from wheeze.__main__ import _device, main
from wheeze.fetch import ARCHIVE, SPLIT as SPLIT_SOURCE


class CommandTests(unittest.TestCase):
    def test_cpu_fallback_and_unavailable_gpus(self):
        with patch("torch.cuda.is_available", return_value=False), \
             patch("torch.backends.mps.is_available", return_value=False):
            self.assertEqual(_device("auto"), "cpu")
            self.assertEqual(_device("cpu"), "cpu")
            for device in ("mps", "cuda"):
                with self.assertRaisesRegex(ValueError, "unavailable"):
                    _device(device)

    def test_training_json_has_no_progress_or_test_metrics(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (directory / SPLIT_SOURCE.name).write_text(SPLIT, encoding="utf-8")
        with archive(STEMS) as zf:
            (directory / ARCHIVE.name).write_bytes(zf.fp.getvalue())
        out = self.enterContext(redirect_stdout(StringIO()))
        err = self.enterContext(redirect_stderr(StringIO()))
        self.enterContext(patch.object(sys, "argv", [
            "wheeze", "--data-dir", str(directory), "--validation-only", "--device", "cpu",
        ]))
        verify = self.enterContext(patch("wheeze.fetch.Source.verify"))

        def validate(*args, **kwargs):
            self.assertTrue(kwargs["validation_only"])
            print("Training progress")
            return {"validation": {"average_precision": 0.5}}, None

        self.enterContext(patch("wheeze.__main__.run", side_effect=validate))
        main()
        result = json.loads(out.getvalue())
        self.assertEqual(verify.call_count, 2)
        self.assertIn("Training progress", err.getvalue())
        self.assertNotIn("test", result)
        self.assertEqual(result["provenance"]["device"], "cpu")
        self.assertEqual(result["provenance"]["torch_threads"], 4)
