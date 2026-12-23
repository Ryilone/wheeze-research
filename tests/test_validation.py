"""Exercise split control flow with inexpensive spy models, including repeat patients."""

import unittest
from unittest.mock import patch

import numpy as np

from wheeze.data import CycleSet
from wheeze.detector import Inputs, VIEWS
from wheeze.validation import cross_fit, stress_test, validate


def examples():
    patients = np.repeat(np.arange(100, 110), 2)
    # Patient 100 contributes to both equipment categories.
    devices = np.where(patients < 105, "A", "B")
    devices[1] = "B"
    names = np.array([f"{p}_1b1_Al_sc_{d}" for p, d in zip(patients, devices)])
    labels = np.tile([0, 1], 10)
    data = CycleSet(
        signals=[np.zeros(10)] * len(patients), stems=names, bounds=np.tile([[0, 1], [1, 2]], (10, 1)),
        patients=patients, devices=devices, y=labels, crackles=np.zeros_like(labels),
    )
    # Row numbers make accidental access to validation rows visible to the spy.
    x = Inputs(np.arange(len(patients)), {})
    return x, data


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.x, self.data = examples()
        self.fits = []
        self.groups = []
        self.scored = []

        def fit(inputs, y, device):
            train = inputs.periodic
            np.testing.assert_array_equal(y, self.data.y[train])
            people = self.data.patients[train]
            self.fits.append(set(people))

            def components(rows):
                held = rows.periodic
                self.scored.extend(held)
                self.groups.append((set(people), set(self.data.patients[held])))
                self.assertFalse(set(people) & set(self.data.patients[held]))
                return {name: held.astype(float) for name in ["periodicity", *VIEWS]}

            return type("Spy", (), {"components": staticmethod(components)})()

        self.enterContext(patch("wheeze.validation.detector.fit", side_effect=fit))
        self.enterContext(patch("builtins.print"))

    def test_device_check_excludes_every_recording_of_shared_patients(self):
        parts = cross_fit(self.x, self.data, self.data.devices, "cpu")
        self.assertEqual(len(self.fits), 2)
        for people in self.fits:
            self.assertNotIn(100, people)
        self.assertCountEqual(self.scored, np.arange(len(self.data.y)))
        for scores in parts.values():
            np.testing.assert_array_equal(scores, self.x.periodic)

    def test_cannot_hold_out_the_only_device(self):
        with self.assertRaises(ValueError):
            cross_fit(self.x, self.data, np.zeros(20), "cpu")

    def test_inner_fits_and_calibration_exclude_the_outer_patients(self):
        folds = self.data.patients % 5
        outer_scores = np.arange(len(folds), dtype=float)
        result = stress_test(self.x, self.data, folds, outer_scores, "cpu")
        self.assertEqual(len(result["inner_selections"]), 5)
        # 5 primary, 2 devices, 5+5 reshuffled fits in each inner selection.
        self.assertEqual(len(self.groups), 5 * 17)
        for k in range(5):
            excluded = set(self.data.patients[folds == k])
            for train, valid in self.groups[k * 17:(k + 1) * 17]:
                self.assertFalse((train | valid) & excluded)
        for name, counts in result["pooled_confusion"].items():
            self.assertEqual(sum(counts.values()), len(folds))
            for key, value in counts.items():
                self.assertEqual(
                    value, sum(row["held_out_confusion"][name][key]
                               for row in result["inner_selections"])
                )
            self.assertEqual(result["pooled_metrics"][name]["accuracy"],
                             (counts["tp"] + counts["tn"]) / len(folds))

    def test_device_holdout_skipped_when_it_would_remove_all_training_patients(self):
        self.data.devices[:] = "A"
        result, folds, scores = validate(self.x, self.data, "cpu")
        self.assertEqual(set(result["calibration"]), {"grouped", "shuffled_42", "shuffled_617"})
        self.assertEqual(len(self.fits), 15)
        self.assertEqual(len(folds), len(scores))
        self.assertTrue(np.isfinite(scores).all())
