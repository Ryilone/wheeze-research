import unittest
from unittest.mock import patch

import numpy as np

from replication.uncertainty import bootstrap
from wheeze.assessment import bootstrap as unstratified


class FixedDraws:
    """Stand in for the generator with draws chosen by hand."""

    def __init__(self, *draws):
        self.draws = list(draws)

    def integers(self, high, size):
        draw = np.array(self.draws.pop(0))
        assert len(draw) == size and draw.max() < high
        return draw


def fixed(*draws):
    return patch("replication.uncertainty.np.random.default_rng",
                 return_value=FixedDraws(*draws))


class StratifiedBootstrapTest(unittest.TestCase):
    def setUp(self):
        # Synthetic patients: a and b are in 2022, c and d in 2023. Rows are interleaved.
        rows = [
            ("c", 2023, 1, 1, 1), ("a", 2022, 1, 1, 1), ("d", 2023, 0, 0, 1),
            ("b", 2022, 1, 0, 0), ("c", 2023, 1, 1, 0), ("a", 2022, 0, 0, 1),
            ("d", 2023, 0, 1, 0), ("b", 2022, 0, 1, 0), ("c", 2023, 0, 0, 0),
        ]
        patients, years, y, calls, reference = map(np.array, zip(*rows))
        self.y, self.patients, self.years = y, patients, years
        self.calls, self.reference = calls.astype(bool), reference.astype(bool)

    def run_bootstrap(self, **changes):
        args = {"y": self.y, "calls": self.calls, "patients": self.patients,
                "years": self.years, "repeats": 200, **changes}
        return bootstrap(**args)

    def assert_point(self, intervals, expected):
        self.assertEqual(intervals.keys(), expected.keys())
        for name, value in expected.items():
            np.testing.assert_allclose(intervals[name], [value, value], err_msg=name)

    def test_one_draw_matches_hand_counts_for_both_models(self):
        # 2022 draws b twice and 2023 draws c and d once each.
        with fixed([1, 1], [0, 1]):
            result = self.run_bootstrap(reference=self.reference, repeats=1)
        # Calls: TP 2, FN 2, FP 3, TN 2. Reference: TP 1, FN 3, FP 1, TN 4.
        self.assert_point(result["percentile_95"], {
            "precision": 2 / 5, "sensitivity": 1 / 2, "specificity": 2 / 5,
            "f1": 4 / 9, "balanced_accuracy": 0.45, "accuracy": 4 / 9,
        })
        self.assert_point(result["paired_change_95"], {
            "precision": -0.1, "sensitivity": 0.25, "specificity": -0.4,
            "f1": 1 / 9, "balanced_accuracy": -0.075, "accuracy": -1 / 9,
        })

    def test_one_year_matches_the_unstratified_bootstrap(self):
        for reference in (None, self.reference):
            expected = unstratified(self.y, self.calls, self.patients,
                                    reference=reference, repeats=200, seed=7)
            result = self.run_bootstrap(years=np.full(len(self.y), 2022),
                                        reference=reference, seed=7)
            self.assertEqual(result, expected)

    def test_each_year_keeps_its_patient_count(self):
        # Only the single 2023 patient has wheeze, so every draw must include them.
        y = np.array([0, 0, 0, 1])
        result = self.run_bootstrap(
            y=y, calls=np.array([True, False, False, True]),
            patients=np.array([1, 2, 3, 4]), years=np.array([2022, 2022, 2022, 2023]),
        )
        self.assertEqual(result["draws_with_both_classes"], 200)
        self.assertEqual(result["percentile_95"]["sensitivity"], [1.0, 1.0])

    def test_reproducible_and_independent_of_row_order(self):
        first = self.run_bootstrap(reference=self.reference)
        self.assertEqual(first, self.run_bootstrap(reference=self.reference))
        order = np.random.default_rng(1).permutation(len(self.y))
        self.assertEqual(first, self.run_bootstrap(
            y=self.y[order], calls=self.calls[order], patients=self.patients[order],
            years=self.years[order], reference=self.reference[order],
        ))
        # Few repeats, as four patients soon reach the same extremes for any seed.
        seeds = [self.run_bootstrap(seed=s, repeats=2)["percentile_95"] for s in range(5)]
        self.assertTrue(any(other != seeds[0] for other in seeds))

    def test_identical_models_have_no_paired_change(self):
        result = self.run_bootstrap(reference=self.calls.copy())
        for interval in result["paired_change_95"].values():
            self.assertEqual(interval, [0.0, 0.0])

    def test_no_calls_leave_precision_undefined(self):
        result = self.run_bootstrap(calls=np.zeros(len(self.y), dtype=bool))
        self.assertEqual(result["draws_with_precision"], 0)
        self.assertIsNone(result["percentile_95"]["precision"])
        self.assertTrue(result["precision_interval_suppressed_at_boundary"])
        self.assertEqual(result["percentile_95"]["specificity"], [1.0, 1.0])

    def test_one_sided_calls_suppress_precision_intervals(self):
        for calls in (self.y == 1, self.y == 0):
            result = self.run_bootstrap(calls=calls, reference=self.reference)
            self.assertGreater(result["draws_with_precision"], 0)
            self.assertTrue(result["precision_interval_suppressed_at_boundary"])
            self.assertIsNone(result["percentile_95"]["precision"])
            self.assertIsNone(result["paired_change_95"]["precision"])

            # A reference at the boundary affects the comparison only.
            result = self.run_bootstrap(reference=calls)
            self.assertFalse(result["precision_interval_suppressed_at_boundary"])
            self.assertIsNotNone(result["percentile_95"]["precision"])
            self.assertIsNone(result["paired_change_95"]["precision"])

    def test_single_class_draws_are_skipped(self):
        args = {"y": np.array([0, 1]), "calls": np.array([False, True]),
                "patients": np.array([1, 2]), "years": np.array([2022, 2022])}
        with fixed([0, 0], [0, 1], [1, 1]):
            result = bootstrap(**args, repeats=3)
        self.assertEqual((result["draws"], result["draws_with_both_classes"]), (3, 1))
        with fixed([0, 0]), self.assertRaisesRegex(ValueError, "both classes"):
            bootstrap(**args, repeats=1)

    def test_invalid_inputs(self):
        moved = self.years.copy()
        moved[0] = 2022
        cases = {
            "exactly one release year": {"years": moved},
            "one release year per row": {"years": self.years[:-1]},
            "at least one": {"repeats": 0},
            "both classes": {"y": np.zeros_like(self.y)},
            "one binary decision": {"calls": self.calls.astype(int)},
            "one patient per row": {"patients": self.patients[:-1]},
            "Expected both": {"reference": self.reference.astype(int)},
        }
        for message, changes in cases.items():
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                self.run_bootstrap(**changes)


if __name__ == "__main__":
    unittest.main()
