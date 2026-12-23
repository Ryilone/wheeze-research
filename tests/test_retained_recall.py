"""Check one rule on one cohort, keeping the detection count and overlap separate."""

from fractions import Fraction
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from examples.retained_recall import TEST, VIEWS, assess, limits, shared_detections


ROOT = Path(__file__).resolve().parents[1]


def row(tp, fp):
    return dict(test=TEST.copy(), patient_overlap=0,
                confusion=dict(tp=tp, fp=fp, fn=606-tp, tn=2267-fp))


class RetainedRecall(unittest.TestCase):
    def test_match_and_improvement_have_different_minima(self):
        for found, kept, higher in [(374, False, False), (429, False, False),
                                    (430, True, False), (431, True, True), (606, True, True)]:
            with self.subTest(found=found):
                result = assess(row(found, 0))
                self.assertEqual(result["retained"], kept)
                self.assertEqual(result["improved"], higher)
                self.assertEqual(result["met"], kept)
                self.assertFalse(assess(row(found, 1))["met"])

    def test_precision_is_an_exact_fraction_of_calls(self):
        self.assertTrue(assess(row(430, 4))["met_99"])
        self.assertFalse(assess(row(430, 4))["met"])
        self.assertFalse(assess(row(431, 5))["met_99"])
        self.assertTrue(assess(row(495, 5))["met_99"])
        almost = assess(row(296, 3))
        self.assertEqual(almost["precision"], Fraction(296, 299))
        self.assertEqual(f'{float(almost["precision"]):.2%}', "99.00%")
        self.assertFalse(almost["precision_99"])

    def test_no_calls_and_wrong_calls(self):
        empty = assess(row(0, 0))
        self.assertIsNone(empty["precision"])
        self.assertFalse(empty["met"] or empty["precision_99"])
        self.assertEqual(assess(row(0, 1))["precision"], 0)

    def test_goals_cannot_come_from_different_rules(self):
        self.assertFalse(assess(row(10, 0))["met"])
        self.assertFalse(assess(row(430, 444))["met"])
        timed = assess(row(424, 410) | {"met": True})
        self.assertTrue(timed["higher_accuracy"])
        self.assertFalse(timed["retained"] or timed["met"])

    def test_counts_and_pairing_are_different_questions(self):
        c = row(430, 0)["confusion"]
        for changed in (0, 10, 176):
            flips = dict(lost_detections=changed, new_detections=changed)
            self.assertEqual(shared_detections(c, flips), 430-changed)
        for lost, new in [(1, 0), (177, 177), (-1, -1), (True, 1)]:
            with self.assertRaises(ValueError):
                shared_detections(c, dict(lost_detections=lost, new_detections=new))

    def test_cohort_and_integer_guards(self):
        good = row(430, 0)
        invalid = [{}, None, good | {"test": None}]
        invalid.extend(good | {"patient_overlap": k} for k in (1, False, 0.0, None))
        for k, v in (("patients", 48), ("recordings", 390), ("cycles", 2873.0),
                     ("cycles", 14104), ("positive_cycles", 810)):
            invalid.append(good | {"test": TEST | {k: v}})
        for change in ({"fp": False}, {"tp": 430.0}, {"fn": 177}, {"fp": 1, "fn": 175},
                       {"fp": -1, "tn": 2268}, {"points": 7}):
            invalid.append(good | {"confusion": good["confusion"] | change})
        for case in invalid:
            with self.subTest(case=case), self.assertRaises(ValueError):
                assess(case)

    def test_retrospective_limits_have_a_specific_scope(self):
        bound = dict(views=VIEWS, minimum_total_errors_lower_bound=498,
                     minimum_fp_for_higher_recall_lower_bound=379, tp_upper_bound_at_zero_fp=13)
        self.assertEqual(limits(bound), (322, 379, 13))
        with self.assertRaises(ValueError):
            limits(bound | {"views": VIEWS[:-1]})

    def cli(self, directory):
        return subprocess.run([sys.executable, "-B", "-S", "-m", "examples.retained_recall",
                               "--report-dir", directory], cwd=ROOT, capture_output=True, text=True)

    def test_saved_pairing_and_floors_without_ml_libraries(self):
        result = self.cli(ROOT/"reports")
        self.assertEqual(result.returncode, 0, result.stderr)
        output = " ".join(result.stdout.split())
        self.assertIn("Timed primary 424 410 420 10 4 50.84% 69.97% 79.39% 5 no", output)
        self.assertIn("Refit margin 7 41 7 423 0", output)
        self.assertIn("at least 322 false calls at 430 or more hits", output)
        self.assertIn("at least 379 at 431 or more", output)
        self.assertNotIn("SPRSound", output)

    def test_corrupt_reports_do_not_print_partial_results(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)/"reports"
            shutil.copytree(ROOT/"reports", folder)
            for name in ("challenge.json", "confirmation.json"):
                path = folder/name
                raw = path.read_bytes()
                data = json.loads(raw)
                study = data.get("icbhi", data)
                case = next(iter(study["decisions"].values()))
                case["changed_calls"]["lost_detections"] += 1
                path.write_text(json.dumps(data))
                result = self.cli(folder)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertFalse(result.stdout)
                self.assertNotIn("Traceback", result.stderr)
                path.write_bytes(raw)


if __name__ == "__main__":
    unittest.main()
