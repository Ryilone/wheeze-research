"""The limits are properties of common decisions, never estimated model scores."""

from fractions import Fraction
from itertools import product
import unittest

from examples.group_bounds import bounds, max_sites


class CommonDecision(unittest.TestCase):
    def test_reference_numbers(self):
        self.assertEqual(bounds(606, 259, 7, 430), {
            "tp_at_zero_fp": 347, "tp_upper_at_99": 365,
            "fp_lower_for_gain": 14, "precision_upper_for_gain": Fraction(431, 445),
            "different_groups_at_99": 10, "different_groups_at_100": 14,
        })

    def test_limit_from_sessions_ignores_unrelated_recordings(self):
        stems = ["x_1_a_mc_m", "x_1_b_mc_m", "x_1_c_mc_m", "y_1_d_mc_m",
                 "x_1_e_mc_n", "x_2_f_mc_m", "x_1_g_sc_m"]
        self.assertEqual(max_sites(stems), 3)
        self.assertEqual(max_sites(stems[-1:]), 1)

    def test_enumerated_shared_and_site_specific_calls(self):
        # Mixed groups have 1–3 positives and one or two negatives.
        for free in (0, 92, 191):
            for groups in (((1, 1), (2, 2)), ((3, 1), (2, 1)), ((1, 2), (1, 2))):
                total = free + sum(p for p, _ in groups)
                ref = free + 1
                result = bounds(total, total - free, 4, ref)
                choices = [list(product(range(p + 1), range(n + 1))) for p, n in groups]
                for decisions in product(*choices):
                    tp = free + sum(a for a, _ in decisions)
                    fp = sum(b for _, b in decisions)
                    changed = sum(d not in ((0, 0), c) for d, c in zip(decisions, groups))
                    if changed == 0:
                        if fp == 0:
                            self.assertLessEqual(tp, result["tp_at_zero_fp"])
                        if tp >= 99 * fp:
                            self.assertLessEqual(tp, result["tp_upper_at_99"])
                        if tp > ref:
                            self.assertGreaterEqual(fp, result["fp_lower_for_gain"])
                            self.assertLessEqual(Fraction(tp, tp + fp), result["precision_upper_for_gain"])
                    if tp > ref and tp >= 99 * fp:
                        self.assertGreaterEqual(changed, result["different_groups_at_99"])
                        if not fp:
                            self.assertGreaterEqual(changed, result["different_groups_at_100"])

    def test_zero_mixed_groups_and_invalid_support(self):
        self.assertEqual(bounds(40, 0, 3, 10)["precision_upper_for_gain"], 1)
        for args in [(5, 10, 7, 1), (5, 1, 1, 1), (5, 1, 2, 5), (1, False, 2, 0)]:
            with self.assertRaises(ValueError):
                bounds(*args)
