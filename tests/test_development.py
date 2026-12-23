"""The reserved-date diagnostic shares no predictions or labels with ICBHI."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from tests.test_joint import source
from tests.test_transfer import scores
from wheeze import development
from wheeze.auxiliary import EVENTS


class DevelopmentTests(unittest.TestCase):
    def test_missing_or_one_class_development_data_cannot_erase_the_benchmark(self):
        data = source()
        model = SimpleNamespace(components=lambda waves: scores(np.ones(len(waves))))
        selection = {
            "previous_primary": {"threshold": -100},
            "controls_on_complete_recordings": {"without_corroboration": {"strict": None}},
            "cutoffs": {},
        }
        with patch.object(development.detector, "transform", side_effect=lambda waves: waves):
            result = development.compare(data, model, selection)
        self.assertIsNone(result["previous"]["metrics"])
        self.assertEqual(result["previous"]["confusion"]["tp"], 5)
        data.development[:] = False
        self.assertIn("unavailable", development.compare(data, model, selection))

    def test_only_reserved_clips_score_and_short_overlaps_stay_in_context(self):
        data = source()
        data.events[1] = 0
        wheeze = EVENTS.index("Wheeze")
        data.events[1, :10, wheeze] = 1
        data.events[1, 300:309, wheeze] = 1
        data.events[1, 600:610, wheeze] = 1
        selection = {
            "previous_primary": {"threshold": -100},
            "controls_on_complete_recordings": {"without_corroboration": {"strict": None}},
            "cutoffs": {
                "primary": {"threshold": -100},
                "strict": {"threshold": 100},
                "high_precision": None,
            },
        }

        def predict(waves):
            # All five windows, including the ambiguous second one, enter the model.
            np.testing.assert_array_equal(waves.ravel(), data.samples[1] / 32768.0)
            return scores(np.ones(len(waves)))

        model = SimpleNamespace(components=predict)
        with patch.object(development.detector, "transform", side_effect=lambda waves: waves):
            result = development.compare(data, model, selection)
        self.assertEqual(result["recordings"], 1)
        self.assertEqual(result["date_groups"], 1)
        self.assertEqual(result["all_windows"], 5)
        self.assertEqual(result["ambiguous_windows_excluded_from_metrics"], 1)
        self.assertEqual(result["scored_windows_with_binary_targets"], 4)
        self.assertEqual(result["positive_windows"], 2)
        self.assertIsNone(result["high_precision"])
        self.assertIsNone(result["without_corroboration_strict"])
        self.assertIsNone(result["strict"]["metrics"]["precision"])
        self.assertEqual(result["primary"]["confusion"], {"tp": 2, "fp": 2, "tn": 0, "fn": 0})
        json.dumps(result, allow_nan=False)
