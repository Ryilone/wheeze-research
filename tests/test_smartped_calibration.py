"""Hand-computed calibration cases. All numbers are synthetic."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression

from smartped import model
from wheeze import periodicity

PRIMARY = np.array([[12, 24, 6, 48],         # clears every margin
                    [6.5, 12.5, 3.5, 25],    # clears every margin, median 9.5 below the cutoff 10
                    [11, 20, -50, 11],       # median 11, mean -2
                    [12, 24, 2, 48],         # fails only the margin with the smallest scale
                    [12, 24, 6, 24],         # ties the last margin
                    [10, 10, 10, 10]])       # exactly at the cutoff
BASELINE = np.array([[105, 90, 200, 100], [111, 150, 130, 112], [90, 109, 115, 120],
                     [0, 0, 0, 0], [120, 120, 120, 120], [130, 130, 130, 130]])


def calibrated():
    """Fold 0 is held out. Each fold has five children, the first with both labels."""
    fold, y = np.repeat(np.arange(5), 6), np.tile([0, 0, 0, 0, 0, 1], 5)
    child = 10 * fold + np.tile([0, 1, 2, 3, 4, 0], 5)
    unit, predictions = np.array([-9., 0, 1, 2, 4, 10]), {}
    for k in (4, 2, 1, 3):
        rows = {name: np.full(30, np.nan) for name in model.SCORES}
        rows["primary"][fold == k] = unit * (1, 2, .5, 4)[k - 1]
        rows["baseline"][fold == k] = 100 + unit * (4, .5, 2, 1)[k - 1]
        rows["format"][fold == k] = -unit
        for name, test in (("primary", PRIMARY), ("baseline", BASELINE), ("format", -PRIMARY)):
            rows[name][fold == 0] = test[:, k - 1]
        predictions[k] = rows
    return y, child, fold, 0, predictions


class CalibrationTests(unittest.TestCase):
    def test_reciprocal_fits_concentrate_strict_errors_in_at_most_one_fold(self):
        # Give all negatives in a selected fold an unusually high score.
        # A tie between two such folds blocks either fold's negative calls.
        child, y = np.repeat(np.arange(20), 2), np.tile([1, 0], 20)
        fold = child % 5
        x = model.Inputs(*(np.tile(np.arange(40)[:, None], (1, w)) for w in (54, 20, 3)))
        for high in ((0,), (1,), (3,), (2, 4), (0, 1, 2, 3, 4)):
            def fake(train, labels, unseen):
                rows = unseen.periodic[:, 0]
                values = np.where(y[rows] == 1, .5, np.isin(fold[rows], high).astype(float))
                return {name: values for name in model.SCORES}
            with self.subTest(high=high), patch.object(model, "predict", side_effect=fake):
                _, calls, _ = model.crossfit(x, y, child, fold)
                fp = calls["strict"] & (y == 0)
                self.assertEqual(int(fp.sum()), 4 if len(high) == 1 else 0)
                self.assertLessEqual(len(set(fold[fp])), 1)

    def test_scales_medians_and_strict_intersection(self):
        scores, calls, settings = model.decide(*calibrated())
        self.assertEqual(settings, {"baseline": 110., "primary": 10., "strict_margins": [6., 12., 3., 24.]})
        np.testing.assert_array_equal(scores["primary"], [18, 9.5, 11, 18, 18, 10])
        np.testing.assert_array_equal(scores["baseline"], [102.5, 121, 112, 0, 120, 130])
        np.testing.assert_array_equal(scores["format"], [-18, -9.5, -11, -18, -18, -10])
        np.testing.assert_array_equal(calls["primary"], [1, 0, 1, 1, 1, 1])
        np.testing.assert_array_equal(calls["baseline"], [0, 1, 1, 0, 1, 1])
        np.testing.assert_array_equal(calls["strict"], [1, 0, 0, 0, 0, 0])

    def test_one_fold_with_too_few_negative_children(self):
        for groups, margin, strict in (([0, 0, 1, 2, 3, 0], 3., 1), ([0, 0, 1, 1, 2, 9], None, 0)):
            y, child, fold, held, predictions = calibrated()
            child[fold == 3] = 30 + np.array(groups)
            _, calls, settings = model.decide(y, child, fold, held, predictions)
            self.assertEqual(settings["strict_margins"], [6., 12., margin, 24.])
            np.testing.assert_array_equal(calls["primary"], [1, 0, 1, 1, 1, 1])
            np.testing.assert_array_equal(calls["strict"], [strict, 0, 0, 0, 0, 0])

    def test_ten_disjoint_fits_and_both_orientations(self):
        child, y, row = np.repeat(np.arange(20), 2), np.tile([1, 0], 20), np.arange(40)
        fold, shift, pairs = child % 5, np.array([0, 1, 5, 20, 100]), []
        x = model.Inputs(*(np.tile(row[:, None], (1, width)) for width in (54, 20, 3)))

        def fake(train, labels, unseen):
            a, b = train.periodic[:, 0], unseen.periodic[:, 0]
            pair = np.unique(fold[b])
            pairs.append(tuple(pair))
            np.testing.assert_array_equal(a, row[~np.isin(fold, pair)])
            np.testing.assert_array_equal(b, row[np.isin(fold, pair)])
            np.testing.assert_array_equal(labels, y[a])
            self.assertFalse(set(child[a]) & set(child[b]))
            s = b + shift[pair.sum() - fold[b]]
            return {"baseline": -3 * s, "primary": s, "format": 7 * s}
        with patch.object(model, "predict", side_effect=fake):
            scores, _, _ = model.crossfit(x, y, child, fold)
        self.assertEqual(sorted(pairs), [(a, b) for a in range(5) for b in range(a + 1, 5)])
        expected = row + np.array([12.5, 12.5, 10.5, 3, 3])[fold]
        for name, scale in (("baseline", -3), ("primary", 1), ("format", 7)):
            np.testing.assert_array_equal(scores[name], scale * expected)

    def test_primary_blend(self):
        rng, y, fits = np.random.default_rng(7), np.tile([1, 0, 0], 20), []
        train, new = (model.Inputs(*(rng.normal(size=(n, m)) for m in (54, 20, 3))) for n in (60, 3))
        new.tracks[:, 0] = [50, -50, 0]
        p = np.array([0, .2, 1])

        def record(**kwargs):
            fits.append(LogisticRegression(**kwargs))
            return fits[-1]

        with (patch.object(model, "LogisticRegression", side_effect=record),
              patch.object(model, "ExtraTreesClassifier") as trees):
            trees.return_value.predict_proba.return_value = np.column_stack((1 - p, p))
            scores = model.predict(train, y, new)
        trees.assert_called_once_with(n_estimators=384, max_features="sqrt", min_samples_leaf=3,
                                      random_state=42, n_jobs=1)
        self.assertAlmostEqual(fits[0].alpha, len(y) * y.mean() * (1 - y.mean()) / 4)
        original = periodicity.fit(train.periodic, y)
        base = periodicity._interactions(original.scaler.transform(new.periodic))
        extra = np.clip((new.tracks - train.tracks.mean(0)) / train.tracks.std(0), -4, 4)
        linear = fits[0].decision_function(np.column_stack((base, np.sqrt(108 / 20) * extra)))
        blend = (linear + logit([1 / 768, .2, 767 / 768])) / 2
        np.testing.assert_allclose(scores["primary"], blend, atol=1e-10)
        np.testing.assert_allclose(scores["baseline"], original.classifier.decision_function(base), atol=1e-10)
        for call, part in ((trees.return_value.fit, train), (trees.return_value.predict_proba, new)):
            np.testing.assert_array_equal(call.call_args.args[0], np.column_stack((part.periodic, part.tracks)))
