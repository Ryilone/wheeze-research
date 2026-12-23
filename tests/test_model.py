import unittest

import numpy as np

from wheeze.model import f1_threshold, fit, patient_folds, select


class PatientFoldTests(unittest.TestCase):
    def test_folds_keep_patients_together_and_cover_both_classes(self):
        patients = np.tile([101, 102, 103, 104, 105, 106], 2)
        y = np.tile([0, 0, 0, 1, 1, 1], 2)
        folds = patient_folds(y, patients, n_folds=3)

        np.testing.assert_array_equal(folds, patient_folds(y, patients, n_folds=3))
        for patient in np.unique(patients):
            self.assertEqual(len(np.unique(folds[patients == patient])), 1)
        for fold in range(3):
            self.assertEqual(set(y[folds == fold]), {0, 1})

    def test_rejects_positives_confined_to_one_patient(self):
        with self.assertRaises(ValueError):
            patient_folds(np.array([1, 1, 0, 0]), [101, 101, 102, 103], n_folds=2)


class ThresholdTests(unittest.TestCase):
    def test_includes_all_scores_equal_to_cutoff(self):
        y = np.array([1, 1, 0, 0])
        scores = np.array([0.9, 0.5, 0.5, 0.1])
        threshold, f1 = f1_threshold(y, scores)
        self.assertEqual(threshold, 0.5)
        np.testing.assert_array_equal(scores >= threshold, [True, True, True, False])
        self.assertAlmostEqual(f1, 4 / 5)

    def test_prefers_higher_cutoff_when_f1_ties(self):
        # Predicting the top score and predicting all four both give F1 = 2/3.
        threshold, f1 = f1_threshold([1, 0, 0, 1], [0.9, 0.8, 0.7, 0.6])
        self.assertEqual(threshold, 0.9)
        self.assertAlmostEqual(f1, 2 / 3)

    def test_f1_tie_survives_precision_recall_rounding(self):
        # The top five give 6/9 and all eight give 8/12.
        y = np.array([1, 0, 1, 0, 1, 0, 0, 1])
        scores = np.arange(8, 0, -1) / 8
        threshold, f1 = f1_threshold(y, scores)
        self.assertEqual(threshold, 0.5)
        self.assertAlmostEqual(f1, 2 / 3)


class SelectionTests(unittest.TestCase):
    def test_selected_threshold_uses_held_out_patient_scores(self):
        # Each patient has two cycles with identical energy. Only ridge separates them.
        patients = np.repeat([1, 2, 3, 4, 5], 2)
        y = np.tile([0, 1], 5)
        x = np.column_stack([patients, patients * (2 * y - 1)])
        chosen, validation = select(x, y, patients, ["energy_mean", "ridge_mean"])
        np.testing.assert_array_equal(chosen, [True, True])
        selected = validation["selected"]
        self.assertAlmostEqual(selected["average_precision"], 1.0)

        scores = np.empty(len(y))
        for patient in np.unique(patients):
            held_out = patients == patient
            train = x[~held_out]
            model = fit(train, y[~held_out], selected["penalty"])
            np.testing.assert_allclose(model[0].mean_, train.mean(axis=0))
            np.testing.assert_allclose(model[0].scale_, train.std(axis=0))
            scores[held_out] = model.predict_proba(x[held_out])[:, 1]

        self.assertAlmostEqual(selected["threshold"], scores[y == 1].min())
        self.assertAlmostEqual(selected["f1"], 1.0)
