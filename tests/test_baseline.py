"""The small CPU example and the full comparison use the same grouped baseline."""

import unittest
from unittest.mock import patch

from examples import baseline
from examples.verify_reports import check_baseline
from tests.test_data import archive
from wheeze.data import ROOT


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.names = [f"{i}_1b1_Al_sc_A" for i in range(101, 108)]
        self.split = "\n".join(f"{s} {'train' if i < 5 else 'test'}"
                               for i, s in enumerate(self.names))
        self.source = self.enterContext(archive(self.names))

    def test_selection_never_opens_test_members(self):
        with patch.object(self.source, "open", wraps=self.source.open) as opened:
            training = baseline.run(self.source, self.split, validation_only=True)
        expected = {ROOT + s + ext for s in self.names[:5] for ext in (".wav", ".txt")}
        self.assertEqual({call.args[0] for call in opened.call_args_list}, expected)
        self.assertNotIn("test", training)
        test = baseline.run(self.source, self.split)
        self.assertEqual(training["validation"], test["validation"])
        self.assertEqual(test["split"]["final_shared_patients"], 0)
        self.assertEqual(sum(test["confusion"].values()), 8)
        self.assertEqual(test["test"]["patients"], 2)
        self.assertEqual(test["threshold"], training["validation"]["selected"]["threshold"])

    def test_saved_comparison_requires_the_same_cutoff_and_cohort(self):
        row = baseline.run(self.source, self.split)
        earlier = dict(row, patient_overlap=0, logistic_baseline=row)
        previous = dict(row, previous=row)
        self.assertIn("logistic", check_baseline(earlier, previous))
        with self.assertRaisesRegex(ValueError, "cohorts"):
            check_baseline(earlier, dict(previous, test={}))
        with self.assertRaisesRegex(ValueError, "counts"):
            check_baseline(earlier, dict(previous, previous={"confusion": {}}))
        with self.assertRaisesRegex(ValueError, "cutoff"):
            check_baseline(dict(earlier, logistic_baseline=dict(row, threshold=-1)), previous)
        broken = dict(row, metrics=dict(row["metrics"], accuracy=-1))
        with self.assertRaisesRegex(ValueError, "accuracy"):
            check_baseline(dict(earlier, logistic_baseline=broken), previous)
