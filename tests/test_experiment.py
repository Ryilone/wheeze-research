"""End-to-end checks using synthetic data, without downloading ICBHI."""

import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np
import torch

from tests.test_data import archive
from wheeze.data import ROOT
from wheeze.experiment import _score_summary, run
from wheeze.figure import figure


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        self.stems = [f"{i}_1b1_Al_sc_A" for i in range(101, 108)]
        self.split = "\n".join(
            f"{stem} {'train' if i < 5 else 'test'}" for i, stem in enumerate(self.stems)
        )
        self.archive = self.enterContext(archive(self.stems))
        self.enterContext(redirect_stdout(StringIO()))

    def test_validation_only_does_not_open_test_members(self):
        expected = {ROOT + stem + ext for stem in self.stems[:5] for ext in (".wav", ".txt")}
        # Exercise both paths, including all nested splits. Only the expensive
        # CNN fits are replaced here. The full-run test trains the real model.
        self.enterContext(patch("wheeze.network.fit", return_value=[]))
        self.enterContext(patch("wheeze.network.predict",
                                side_effect=lambda models, x: np.zeros(len(x))))
        for args in ({"validation_only": True}, {"stress": True}):
            with self.subTest(args=args):
                with patch.object(self.archive, "open", wraps=self.archive.open) as opened:
                    report, predictions = run(self.archive, self.split, **args)
                self.assertEqual({call.args[0] for call in opened.call_args_list}, expected)
                self.assertIsNone(predictions)
                self.assertNotIn("test", report)
                self.assertEqual(report["train"]["cycles"], 20)
                self.assertEqual("stress_test" in report, "stress" in args)

    def test_full_report_counts_cycles_and_renders(self):
        report, predictions = run(self.archive, self.split, repeats=10)
        self.assertEqual(report["patient_overlap"], 0)
        self.assertEqual(report["test"]["patients"], 2)
        self.assertEqual(report["test"]["positive_cycles"], 4)
        self.assertEqual(sum(report["confusion"].values()), 8)
        self.assertEqual(sum(report["logistic_baseline"]["confusion"].values()), 8)
        self.assertIn("paired_change_95", report["bootstrap"])
        single = report["cycle_only_ablation"]
        self.assertIn("paired_change_95", single["bootstrap"])
        self.assertEqual(single["change_from_primary"]["accuracy"],
                         single["metrics"]["accuracy"] - report["metrics"]["accuracy"])
        self.assertFalse(report["target_check"]["all_three"])
        self.assertFalse(report["goal"]["met"])
        self.assertTrue(report["goal"]["logistic_counts_reproduced"])
        self.assertIsNone(report["strict"])
        self.assertIsNone(report["conservative"])
        self.assertTrue(all(len(x) == 8 for x in predictions))
        self.assertEqual(report["constant_baseline"]["average_precision"], 0.5)
        json.dumps(report, allow_nan=False)
        svg = ElementTree.fromstring(figure(report, *predictions))
        self.assertTrue(svg.tag.endswith("svg"))

    def test_goal_uses_strict_and_the_original_counts(self):
        # Force a perfect strict setting and an all-positive primary setting.
        # Every reference, threshold and score below belongs to a synthetic fixture.
        validation = {
            "cutoffs": {"primary": {"threshold": -2}, "strict": {"threshold": 0},
                        "conservative": {"threshold": 0.5}},
            "average_precision": 0.5,
            "cycle_only_cutoff": {"threshold": 0},
        }
        z = np.tile([-1.0, -1.0, 1.0, 1.0], 2)
        original = dict(tp=1, fp=1, fn=3, tn=3)
        self.enterContext(patch("wheeze.experiment.validate",
                                return_value=(validation, None, np.zeros(20))))
        self.enterContext(patch("wheeze.network.fit", return_value=[]))
        self.enterContext(patch("wheeze.network.predict",
                                side_effect=lambda models, x: np.zeros(len(x))))
        self.enterContext(patch("wheeze.detector.combine", return_value=(z, z)))
        report, predictions = run(self.archive, self.split, repeats=5, original_counts=original)
        self.assertFalse(report["goal"]["logistic_counts_reproduced"])
        self.assertEqual(report["goal"]["reference_confusion"], original)
        self.assertFalse(report["target_check"]["all_three"])
        self.assertTrue(report["goal"]["met"])
        self.assertEqual(report["goal"]["deciding_cutoff"], "strict")
        self.assertIn("Conservative", figure(report, *predictions))

        # Perfect secondary performance cannot rescue a missed strict target.
        validation["cutoffs"]["strict"]["threshold"] = -2
        report, _ = run(self.archive, self.split, repeats=5, original_counts=original)
        self.assertTrue(report["conservative"]["target_check"]["all_three"])
        self.assertFalse(report["goal"]["met"])

    def test_score_fingerprints_include_order_and_ignore_native_encoding(self):
        x = np.array([-1, 0, 1])
        result = _score_summary(x)
        self.assertEqual(result, _score_summary(x.astype(">f8")))
        self.assertEqual(result["percentiles"]["50"], 0)
        self.assertNotEqual(result["sha256_float64_le"], _score_summary(x[::-1])["sha256_float64_le"])
        with self.assertRaises(ValueError):
            _score_summary([0, np.nan, 1])
