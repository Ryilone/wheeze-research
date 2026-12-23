"""Decision rules on fabricated scores, including ties and unavailable cutoffs."""

import unittest
from types import SimpleNamespace

import numpy as np

from wheeze import confirm_validation, confirmation as rules
from wheeze.event_images import CELLS
from wheeze.phase import Confirmation


class ConfirmationTests(unittest.TestCase):
    def setUp(self):
        self.frames = np.zeros((3, 4, CELLS))
        self.frames[:, 0, 2:5] = 2
        self.valid = np.ones((3, CELLS), dtype=bool)
        self.support = np.zeros((3, CELLS))
        self.support[:, 3] = 0.6
        self.args = self.frames, self.valid, self.support

    def test_event_and_confirming_path_must_coincide(self):
        self.support[0, 9] = 0.95
        self.support[0, 3] = 0
        self.frames[1, 2, 4] = 3  # A competing label wins in the third cell.
        self.support[2, 7] = 1
        for scores in rules.aligned(*self.args):
            np.testing.assert_array_equal(scores, [0, 0, 0.6])

    def test_padding_cannot_make_a_core_or_a_boundary(self):
        self.valid[0, :2] = False
        self.valid[1, 5:] = False
        self.valid[2, 2] = False
        agreement, bounded = rules.aligned(*self.args)
        np.testing.assert_array_equal(agreement, [0.6, 0.6, 0])
        np.testing.assert_array_equal(bounded, [0, 0, 0])

    def test_boundary_can_be_separated_from_core_by_moderate_scores(self):
        self.frames[:, 0, 1] = 1
        self.frames[:, 0, 5] = 1
        agreement, bounded = rules.aligned(*self.args)
        np.testing.assert_array_equal(agreement, bounded)
        np.testing.assert_array_equal(bounded, [0.6] * 3)

    def test_missing_or_out_of_range_support_is_rejected(self):
        for wrong in (None, self.support[:, 1:], self.support + np.nan, self.support + 1):
            with self.assertRaises(ValueError):
                rules.aligned(self.frames, self.valid, wrong)

    def test_strict_is_nested_and_uses_inclusive_cutoffs(self):
        s = SimpleNamespace(
            primary=np.array([0, 1, 2, 2, -1]), transfer=np.array([3, 2, 3, 2, 5]),
            context=np.array([0, 2, 1, 1, 4]), agreement=np.ones(5) * 0.6,
            bounded=np.array([0.6, 0.6, 0, 0.6, 0.6]),
        )
        cuts = dict(primary=0, transfer_high=2, transfer_strict=3, phase=0.6)
        result = rules.decisions(s, cuts)
        np.testing.assert_array_equal(result["primary"], [1, 1, 1, 1, 0])
        np.testing.assert_array_equal(result["confirmed"], [1, 1, 1, 0, 0])
        np.testing.assert_array_equal(result["strict"], [1, 0, 0, 0, 0])
        for key in ["primary", "transfer_strict", "phase"]:
            locked = rules.decisions(s, {**cuts, key: None})
            self.assertFalse(locked["strict"].any())
        with self.assertRaises(ValueError):
            rules.decisions(s, {**cuts, "phase": np.nan})

    def test_phase_cutoff_strictly_exceeds_shifted_controls(self):
        def value(x):
            return Confirmation(np.array([x]), np.array([0]))

        for x, expected in [(0.1, 0.6), (0.6, 0.7), (np.nextafter(0.9, 0), 0.9),
                            (0.9, 1), (0.93, 1), (np.nextafter(1.0, 0), 1), (1, None)]:
            self.assertEqual(rules.phase_threshold(value(0.1), value(x)), expected)
        with self.assertRaises(ValueError):
            rules.phase_threshold(value(1.1), value(0.1))
        with self.assertRaises(ValueError):
            rules.phase_threshold(value(0.2), value(np.nan))

    def test_event_score_ignores_padding_and_penalizes_competition(self):
        self.valid[:, 5:] = False
        self.frames[0, 0, 9] = 1000
        self.frames[1, 2, 3] = 3
        z = rules.event_scores(self.frames, self.valid)
        self.assertTrue(np.isfinite(z).all())
        self.assertLess(z[1], z[0])
        self.assertEqual(z[0], z[2])

    def test_primary_session_penalty_does_not_cross_patient_boundaries(self):
        stems = np.array(["1_1_L_sc_m", "1_1_L_sc_m", "2_1_L_sc_m"])
        bounds = np.array([[0, 1], [1, 2], [0, 1]])
        parts = {k: np.zeros(3) for k in ["periodicity", "compressed", "contrast", "joint"]}

        def scores():
            predictions = rules.Predictions(parts, self.frames)
            reference = SimpleNamespace(shift=lambda *args: np.zeros(3))
            return rules.combine(predictions, np.zeros(3), self.valid, self.support,
                                 stems, bounds, reference, np.zeros((3, 5)))

        a = scores()
        self.frames[0, 0] = -3
        for values in parts.values():
            values[0] = 9
        b = scores()
        self.assertNotEqual(a.primary[1], b.primary[1])
        self.assertEqual(a.primary[2], b.primary[2])


class SelectionTests(unittest.TestCase):
    def test_event_cutoff_must_beat_every_negative_across_assignments(self):
        y = np.array([0, 1, 1, 0])
        a = np.array([2, 4, 1, 0])
        b = np.array([1, 3, 2, 0])
        cuts = confirm_validation.event_thresholds(y, {"a": a, "b": b})
        self.assertEqual(cuts["strict"], 3)
        b[0] = 3
        cuts = confirm_validation.event_thresholds(y, {"a": a, "b": b})
        self.assertIsNone(cuts["strict"])
        self.assertIsNone(confirm_validation.event_calls(a, cuts)["strict"])
        for scores in ([], [1, 2, 3], [1, 2, 3, np.nan]):
            with self.assertRaises(ValueError):
                confirm_validation.event_thresholds(y, {"a": scores})

    def test_digest_uses_values_but_is_independent_of_key_order(self):
        fp = confirm_validation.fingerprint
        self.assertEqual(fp(dict(a=3, b=2)), fp(dict(b=2, a=3)))
        self.assertNotEqual(fp(dict(a=1)), fp(dict(a=1.1)))
