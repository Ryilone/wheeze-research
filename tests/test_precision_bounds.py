"""Check the published data and tiny rankings with every possible tie structure."""

from fractions import Fraction
from itertools import product
from pathlib import Path
import json
import unittest

from examples.precision_bounds import RankingBound, summarize


def ranking(labels, ends):
    """Exact noninterpolated average precision by score block."""
    points = [(0, 0)]
    total = Fraction(0)
    positives = 0
    for k, (label, end) in enumerate(zip(labels, ends, strict=True), 1):
        positives += label
        if end:
            delta = positives - points[-1][0]
            total += delta * Fraction(positives, k)
            points.append((positives, k - positives))
    return float(total / positives), points


class RankingBoundTests(unittest.TestCase):
    def test_every_cutoff_is_permitted_in_small_rankings_with_ties(self):
        # Keep one intermediate count as the anchor. All other cutoffs,
        # including tied positive/negative groups, must respect the bound.
        for labels in product(range(2), repeat=5):
            p = sum(labels)
            if not 0 < p < len(labels):
                continue
            for ends in product(range(2), repeat=len(labels) - 1):
                ap, points = ranking(labels, (*ends, 1))
                for anchor in points:
                    limit = RankingBound(p, len(labels) - p, ap, [anchor])
                    for hits, false in points:
                        self.assertGreaterEqual(limit.detection_ceiling(false), hits)
                        self.assertLessEqual(limit.false_alarm_floor(hits), false)
                        if hits >= 99 * false:
                            self.assertGreaterEqual(limit.ceiling_at_99(), hits)

    def test_integer_boundary_can_admit_more_hits_with_one_false_alarm(self):
        # First FP followed by exactly 99 positives meets 99%. With any
        # smaller nonzero count of positives this order cannot reach 99%.
        for hits in (98, 99):
            labels = (0,) + (1,) * hits
            ap, points = ranking(labels, [1] * len(labels))
            limit = RankingBound(hits, 1, ap, points)
            self.assertEqual(limit.detection_ceiling(0), 0)
            self.assertEqual(limit.ceiling_at_99(), 99 if hits == 99 else 0)

    def test_stricter_cutoff_cannot_gain_hits_even_with_slack_in_ap(self):
        # First two positives, then one negative, then three more positives.
        ap, _ = ranking([1, 1, 0, 1, 1, 1], [1] * 6)
        limit = RankingBound(5, 1, ap, [(2, 1)])
        self.assertEqual(limit.detection_ceiling(0), 2)
        self.assertEqual(limit.false_alarm_floor(3), 1)
        self.assertEqual(limit.detection_ceiling(1), 5)
        self.assertEqual(limit.ceiling_at_99(), 2)

    def test_ap_and_known_points_restrict_the_count(self):
        # A single positive ranked below three negatives has AP 1/4.
        limit = RankingBound(1, 3, 0.25, [])
        self.assertEqual(limit.false_alarm_floor(1), 3)
        self.assertEqual(limit.false_alarm_floor(0), 0)
        self.assertEqual(limit.detection_ceiling(2), 0)
        self.assertEqual(limit.detection_ceiling(3), 1)
        with self.assertRaisesRegex(ValueError, "too low"):
            RankingBound(1, 3, 0.25, [(1, 2)])
        with self.assertRaises(ValueError):
            limit.false_alarm_floor(2)
        with self.assertRaises(ValueError):
            limit.detection_ceiling(-1)

    def test_invalid_rankings(self):
        for args in ((0, 1, 0.7, []), (1, 0, 1.0, []), (1, 1, float("nan"), []),
                     (1, 1, 1.1, []), (1, 1, 0.9, [(0, 1), (1, 0)]),
                     (1, 2, 1, [(2, 2)]), (1, 2, 1, [(1, 3)])):
            with self.subTest(args=args), self.assertRaises(ValueError):
                RankingBound(*args)

    def test_saved_evaluation_at_full_precision(self):
        path = Path(__file__).resolve().parents[1] / "reports" / "replication.json"
        report = json.loads(path.read_bytes())["combined"]
        self.assertEqual(summarize(report), {
            "needed": 587, "false_alarm_floor": 248,
            "ceiling_at_100": 245, "ceiling_at_99": 251,
        })
        # Exact rational arithmetic verifies the tightest exclusion.
        terms = sum(Fraction(i, i + (0 if i <= 10 else 2 if i <= 252 else
                                    2351 if i <= 628 else 13294)) for i in range(1, 811))
        precise = report["ranking"]["challenger"]["average_precision"]
        self.assertGreater(terms / 810, precise)
        self.assertLess(terms / 810, 0.388)
