"""Check the optional recorder breakdown against synthetic training totals."""

import unittest
from unittest.mock import patch

import numpy as np

from examples.recorder_validation import breakdown, report_device, run
from tests.test_data import archive
from tests.test_validation import examples
from wheeze.data import ROOT


class RecorderValidationTests(unittest.TestCase):
    def test_an_unavailable_backend_requires_a_local_training_report(self):
        self.assertEqual(report_device({"provenance": {"device": "cpu"}}), "cpu")
        with patch("torch.backends.mps.is_available", return_value=False):
            with self.assertRaisesRegex(ValueError, "--training-report runs/reproduction"):
                report_device({"provenance": {"device": "mps"}})

    def test_metadata_comes_from_the_scored_rows_and_cutoffs_are_inclusive(self):
        _, cycles = examples()
        scores = cycles.y.astype(float)
        validation = {
            "cutoffs": {"strict": {"threshold": 1.0}},
            "calibration": {"device": {
                "strict": {"confusion": {"tp": 10, "tn": 10, "fp": 0, "fn": 0}},
            }},
        }
        reported = breakdown(cycles, scores, validation)["strict"]
        self.assertEqual(reported["A"]["patients"], 5)
        self.assertEqual(reported["B"]["patients"], 6)
        self.assertEqual(reported["A"]["confusion"]["tp"], 4)
        self.assertEqual(reported["B"]["confusion"]["tp"], 6)
        with self.assertRaisesRegex(ValueError, "counts changed"):
            breakdown(cycles, np.zeros_like(scores), validation)

    def test_never_reads_test_audio_or_labels(self):
        stems = ["101_1b1_Al_sc_A", "102_1b1_Al_sc_B", "103_1b1_Al_sc_C"]
        split = f"{stems[0]} train\n{stems[1]} train\n{stems[2]} test"
        report = {"validation": {
            "cutoffs": {"primary": {"threshold": 0.0}},
            "calibration": {"device": {
                "primary": {"confusion": {"tp": 4, "tn": 0, "fp": 4, "fn": 0}},
            }},
        }}
        source = self.enterContext(archive(stems))
        opened = self.enterContext(patch.object(source, "open", wraps=source.open))
        predictions = {key: np.ones(8) for key in ("contrast", "compressed", "periodicity")}
        fitted = self.enterContext(patch("examples.recorder_validation.cross_fit",
                                         return_value=predictions))
        result = run(source, split, report, "cpu")
        expected = {ROOT + stem + ext for stem in stems[:2] for ext in (".wav", ".txt")}
        self.assertEqual({call.args[0] for call in opened.call_args_list}, expected)
        np.testing.assert_array_equal(fitted.call_args.args[2], ["A"] * 4 + ["B"] * 4)
        self.assertEqual(set(result["primary"]), {"A", "B"})
