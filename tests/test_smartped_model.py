"""Artificial signals and patient folds for the whole-recording example."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy.signal import chirp

from smartped import model, tracks


def synthetic():
    random = np.random.default_rng(811)
    child = np.repeat(np.arange(30), 4)
    fold = child % 5
    y = np.tile([1, 0, 0, 0], 30)
    x = model.Inputs(random.normal(size=(120, 54)), random.normal(size=(120, 20)),
                     random.normal(size=(120, 3)))
    x.periodic[:, :3] += y[:, None] * 2
    x.tracks[:, 0] += y * 2
    return x, y, child, fold


class SignalTests(unittest.TestCase):
    def test_silent_short_and_invalid(self):
        for x in (np.zeros(30), np.ones(700)):
            self.assertTrue(np.array_equal(tracks.features(x), np.zeros(len(tracks.NAMES))))
        self.assertTrue(np.isfinite(tracks.features(np.arange(12))).all())
        for x in ([], [np.nan], [np.inf], [[1., 2.]]):
            with self.assertRaises(ValueError):
                tracks.features(x)

    def test_distinct_episodes_and_gain(self):
        t = np.arange(16000) / 4000
        rng = np.random.default_rng(45)
        noise = rng.normal(0, .02, len(t))
        width = .8
        window = lambda u: np.where((u > 0) & (u < width), np.sin(np.pi*u/width)**2, 0)
        first = window(t - .5)
        pair = first + window(t - 2.5)
        tone = .25 * chirp(t, 380, 10, 570)
        single = tracks.features(noise + first*tone)
        double = tracks.features(noise + pair*tone)
        self.assertGreater(single[0], .8)
        self.assertLess(single[1], .5)
        self.assertGreater(double[1], .8)
        np.testing.assert_allclose(tracks.features((noise + pair*tone)*.25), double, atol=1e-10)

    def test_voice_and_steady_line(self):
        t = np.arange(16000) / 4000
        noise = np.random.default_rng(53).normal(0, .02, len(t))
        pure = noise + .15 * np.sin(2*np.pi*250*t)
        phase = 2*np.pi*(180*t + 4*t**2)
        voice = noise + sum(.08 * np.sin(phase*m) for m in range(1,6))
        pure, voice = map(tracks.features, [pure,voice])
        self.assertLess(voice[0], pure[0])
        self.assertGreater(voice[10], pure[10])
        self.assertGreater(pure[-1], 5)
        self.assertLess(tracks.features(noise)[0], .5)

    def test_spectral_edge_and_upper_harmonics(self):
        t = np.arange(12000) / 4000
        noise = np.random.default_rng(88).normal(0, .002, len(t))

        def measure(*frequencies):
            x = noise + sum(.12 * np.sin(2 * np.pi * f * t) for f in frequencies)
            return dict(zip(tracks.NAMES, tracks.features(x), strict=True))

        self.assertLess(measure(95)["best"], .5)
        self.assertGreater(measure(110)["best"], .8)
        self.assertLess(measure(250, 500, 750)["polyphony"], .1)
        self.assertGreater(measure(250, 370)["polyphony"], .8)
        self.assertGreater(measure(500, 1000, 1500)["harmonicity"], .35)

    def test_track_span_and_gaps(self):
        def durations(positions):
            contrast = np.zeros((12, len(tracks.FREQ)))
            contrast[positions, 72] = 15
            return [seconds for _, _, seconds in
                    tracks._components(contrast, np.ones_like(contrast))]

        self.assertEqual(durations([0, 1, 2, 3, 4]), [])
        self.assertEqual(durations([0, 1, 2, 3, 4, 5]), [.12])
        self.assertEqual(durations([0, 1, 2, 5, 6]), [.14])
        self.assertEqual(durations([0, 1, 2, 6, 7]), [])


class SelectionTests(unittest.TestCase):
    def test_scores_never_learn_from_evaluation_batch(self):
        x, y, _, fold = synthetic()
        held = np.flatnonzero(fold == 0)
        with patch.object(model, "TREES", 16):
            scores = model.predict(x.take(fold > 1), y[fold > 1], x.take(held))
            one = model.predict(x.take(fold > 1), y[fold > 1], x.take(held[:1]))
            for key in model.SCORES:
                self.assertAlmostEqual(scores[key][0], one[key][0], places=10)

    def test_each_patient_has_one_fold(self):
        x, y, child, fold = synthetic()
        fold[0] = 1
        with self.assertRaisesRegex(ValueError, "child"):
            model.crossfit(x, y, child, fold)

    def test_margin_uses_children_and_negative_recordings(self):
        y = np.array([0,0,0,0,0,1,0])
        people = np.array([1,1,1,2,3,3,4])
        scores = np.array([7.,6.,5.,4.,3.,9.,1.])
        self.assertEqual(model.strict_margin(y, people, scores), 10.)
        self.assertIsNone(model.strict_margin(y[:-1], people[:-1], scores[:-1]))

    def test_boundary_tie_is_rejected(self):
        _, y, child, fold = synthetic()
        predictions = {}
        for k in range(1,5):
            fake = np.full(len(y), np.nan)
            fake[fold == k] = y[fold == k]
            fake[fold == 0] = np.tile([0., 1., 2., 3.], 6)
            predictions[k] = {name: fake.copy() for name in model.SCORES}
        # Constant inner scores make zero the F1 cutoff and the strict margin.
        for k, row in predictions.items():
            row["primary"][fold == k] = 0.
        _, calls, settings = model.decide(y, child, fold, 0, predictions)
        self.assertEqual(settings["strict_margins"], [0.]*4)
        self.assertTrue(calls["primary"].all())
        np.testing.assert_array_equal(calls["strict"], np.tile([False,True,True,True], 6))
        predictions[1]["primary"][np.flatnonzero(fold == 0)[-1]] = 0.
        _, revised, _ = model.decide(y, child, fold, 0, predictions)
        self.assertFalse(revised["strict"][-1])

    def test_held_labels_cannot_change_scores_or_cutoffs(self):
        x, y, patient, fold = synthetic()
        with patch.object(model, "TREES", 12):
            a, b, c = model.crossfit(x, y, patient, fold)
            alt = y.copy()
            alt[fold == 1] = 1 - alt[fold == 1]
            d, e, f = model.crossfit(x, alt, patient, fold)
        for left, right in ((a,d), (b,e)):
            for key in left:
                np.testing.assert_array_equal(left[key][fold==1], right[key][fold==1])
        self.assertEqual(c[1], f[1])
        self.assertTrue((~b["strict"] | b["primary"]).all())


if __name__ == "__main__":
    unittest.main()
