"""Exercise a silent strict cutoff, signed intervals and accessible chart labels."""

import unittest
from xml.etree import ElementTree

from examples.replication_figure import _points, figure


def sample(hits, false, missed, recall, accuracy):
    changes = {"sensitivity": recall, "accuracy": accuracy}
    intervals = {key: [x - .01, x + .01] for key, x in changes.items()}
    return {
        "test": {"events": 120, "patients_with_events": 10, "positive_events": hits + missed},
        "decisions": {"challenger": {
            "primary": {"change_from_reference": changes,
                        "bootstrap": {"paired_change_95": intervals}},
            "strict": {"confusion": {"tp": hits, "fp": false, "fn": missed}},
        }},
    }


class FigureTests(unittest.TestCase):
    def setUp(self):
        self.report = {
            "combined": sample(5, 1, 30, .02, -.0001),
            "years": {"2023": sample(0, 0, 10, -.05, 0),
                      "2024": sample(1, 1, 10, 0, .01),
                      "2025": sample(4, 0, 10, .1, -.01)},
        }
        self.report["combined"]["test"].update(events=360, patients_with_events=30)
        self.chart = ElementTree.fromstring(figure(self.report))
        self.description = self.chart.findtext("{*}desc")
        self.labels = [node.text for node in self.chart.findall("{*}text")]

    def test_only_ordinary_changes_are_plotted(self):
        self.assertEqual(len(self.chart.findall("{*}circle")), 8)
        self.assertIn("360 events · 30 children · 35 annotated wheezes", self.description)
        self.assertIn("challenger minus reference", self.description)
        self.assertIn("paired 95% intervals", self.description)
        self.assertIn("Recall +2.0  [+1.0, +3.0]", self.description)
        self.assertIn("−5.0  [−6.0, −4.0]", self.labels)
        self.assertIn("0  [−1.0, +1.0]", self.labels)
        self.assertEqual(self.chart.get("aria-labelledby"), "title description")

    def test_silence_is_distinct_from_zero_or_perfect_precision(self):
        self.assertIn("No calls", self.labels)
        self.assertIn("No calls, precision undefined, 10 missed", self.description)
        self.assertIn("4 of 4 calls correct, 10 missed", self.description)
        self.assertIn("5 / 6", self.labels)
        self.assertNotIn("0 / 0", self.labels)
        self.assertNotIn("100%", self.description)

    def test_percentage_points_do_not_erase_the_sign_of_small_changes(self):
        for number, label in [(0, "0"), (.00001, "+<0.1"), (-.00001, "−<0.1"),
                              (1, "+100.0"), (-.001, "−0.1")]:
            self.assertEqual(_points(number), label)
        for number in (-1.1, 1.1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                _points(number)
