"""Small synthetic fold tests with row identifiers standing in for pixels."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import numpy as np

from wheeze import time_validation as validation
from wheeze.event_images import CELLS, Images
from wheeze.timing import HEADS, Targets


def _cohort(n):
    patients = np.arange(n).repeat(2)
    labels = np.tile([0, 1], n)
    images = Images(np.arange(2 * n)[:, None], np.tile(np.arange(CELLS + 1), (2 * n, 1)))
    targets = Targets(images, labels, np.full((2 * n, len(HEADS), CELLS), -1.0))
    return validation.Cohort(targets, patients)


class FoldTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))

    def test_both_cohorts_leave_whole_patients_out(self):
        ic, spr = _cohort(7), _cohort(10)
        # One person is recorded on two devices. All their cycles must be
        # absent from each corresponding training set.
        devices = np.array(["A", "B"] + ["A", "A", "B", "B", "C", "C"] * 2)
        spr_folds = spr.folds(3)
        visits = []
        auxiliary = object()

        def fit(primary, extra, external, seed):
            self.assertIs(extra, auxiliary)
            self.assertEqual(seed, 32)
            ids = [s.pixels[:, 0].numpy() for s in [primary, external]]
            visits.append(ids)
            return len(visits)

        def predict(fold, pixels):
            return np.full((len(pixels), len(HEADS), CELLS), float(fold))

        with (patch.object(validation.temporal, "fit", side_effect=fit),
              patch.object(validation.temporal, "predict", side_effect=predict)):
            first, second = validation.cross_fit(ic, auxiliary, spr, devices, "cpu", seed=32)
        self.assertEqual(len(visits), 3)
        for i, (a, b) in enumerate(visits):
            for cohort, held, trained, frames in (
                (ic, devices == "ABC"[i], a, first), (spr, spr_folds == i, b, second)
            ):
                self.assertFalse(np.intersect1d(cohort.patients[trained], cohort.patients[held]).size)
                self.assertTrue(np.all(frames[held] == i + 1))

    def test_missing_groups_never_fall_back_to_a_fit_on_all_rows(self):
        c = _cohort(4)
        with self.assertRaises(ValueError):
            validation.cross_fit(c, object(), c, np.array([1, 2]), "cpu")
        with self.assertRaises(ValueError):
            c.prepare("cpu", exclude=np.ones(8, dtype=bool))
        with self.assertRaises(ValueError):
            validation.Cohort(c.targets, c.patients[:-1])

    def test_invalid_predictions_are_rejected(self):
        c = _cohort(6)
        with (patch.object(validation.temporal, "fit"),
              patch.object(validation.temporal, "predict", return_value=np.nan),
              self.assertRaisesRegex(ValueError, "Incomplete")):
            validation.cross_fit(c, object(), c, c.folds(3), "cpu")
