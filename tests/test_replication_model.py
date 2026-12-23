"""Synthetic checks of the replication detector. No recordings or network training."""

import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from replication import model
from wheeze import spr


def _profiles():
    """Sixteen rows, four per category, with overlapping but distinct centers."""
    labels = np.tile(np.arange(4), 4)
    rng = np.random.default_rng(0)
    centers = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 2, 2]], dtype=float)
    return centers[labels] + rng.normal(scale=.5, size=(16, 3)), labels


def _net(value):
    net = torch.nn.Linear(2, 1)
    with torch.no_grad():
        net.weight.fill_(value)
        net.bias.fill_(0)
    return net


class CategoryTests(unittest.TestCase):
    def test_every_known_kind_has_its_documented_category(self):
        expected = {"Normal": 0, "Fine Crackle": 1, "Coarse Crackle": 1, "Stridor": 2,
                    "Rhonchi": 2, "Wheeze": 3, "Wheeze+Crackle": 3}
        self.assertEqual(set(expected), spr.KNOWN)
        labels = model.categories(np.array(list(expected)))
        self.assertEqual(labels.dtype, np.int64)
        self.assertEqual(labels.tolist(), list(expected.values()))

    def test_unknown_or_two_dimensional_kinds_are_rejected(self):
        for kind in (np.array(["Normal", "wheeze"]), np.array([["Normal"], ["Wheeze"]])):
            with self.subTest(shape=kind.shape), self.assertRaises(ValueError):
                model.categories(kind)


class FeatureTests(unittest.TestCase):
    def test_build_keeps_event_order_and_take_uses_the_same_rows(self):
        timed = mock.Mock(pixels=np.zeros((3, 1)))
        signals = [np.full(2, i) for i in range(3)]
        with (mock.patch.object(model.acoustics, "view", side_effect=lambda x: x[:1]),
              mock.patch.object(model.acoustics, "profiles", side_effect=lambda x: x * 10)):
            features = model.Features.build(signals, timed)
        rows = np.array([True, False, True])
        part = features.take(rows)
        timed.take.assert_called_once_with(rows)
        self.assertIs(part.timed, timed.take.return_value)
        self.assertEqual(part.pixels.tolist(), [[0], [2]])
        self.assertEqual(part.profiles.tolist(), [[0], [20]])

    def test_build_requires_one_image_per_signal(self):
        with self.assertRaises(ValueError):
            model.Features.build([np.zeros(2)], SimpleNamespace(pixels=np.zeros((2, 1))))


class CombineTests(unittest.TestCase):
    def setUp(self):
        self.timed = np.array([-3., 0., 4.])
        self.general = np.array([-1., 0., 1.])
        self.musical = np.array([.5, -1., 2.])
        self.logits = np.array([[0, 0, 0, 0], [3, 1, 0, -2], [-1, 0, 1, 5]], dtype=np.float32)

    def score(self, **changes):
        values = {key: getattr(self, key) for key in ("timed", "general", "musical", "logits")}
        return model.combine(**(values | changes))

    def test_known_value(self):
        # Uniform logits give evidence -log(3); a musical margin of 0.5 gives log(2).
        expected = -3 - 2 - np.log(2) - np.log1p(3 * np.e)
        self.assertAlmostEqual(self.score()[0], expected, places=6)

    def test_score_follows_each_source_in_the_intended_direction(self):
        base = self.score()
        self.assertEqual(base.shape, (3,))
        for key in ("timed", "general", "musical"):
            with self.subTest(key=key):
                self.assertTrue((self.score(**{key: getattr(self, key) + .5}) > base).all())
        for column, sign in enumerate((-1, -1, -1, 1)):
            with self.subTest(column=column):
                logits = self.logits.copy()
                logits[:, column] += 1
                self.assertTrue((sign * (self.score(logits=logits) - base) > 0).all())

    def test_network_and_specialist_only_lower_the_score(self):
        ceiling = self.timed + 2 * self.general
        self.assertTrue((self.score() < ceiling).all())
        certain = np.tile(np.float32([0, 0, 0, 1000]), (3, 1))
        best = self.score(musical=np.full(3, 1000.), logits=certain)
        np.testing.assert_allclose(best, ceiling)
        against = self.score(logits=np.tile(np.float32([1000, 0, 0, 0]), (3, 1)))
        self.assertTrue(np.isfinite(against).all())
        self.assertTrue((against < ceiling - 900).all())

    def test_adding_a_constant_to_all_logits_changes_nothing(self):
        np.testing.assert_allclose(self.score(logits=self.logits + 7), self.score(), rtol=1e-5)

    def test_rows_are_scored_independently(self):
        rows = [2, 0, 1]
        moved = {key: getattr(self, key)[rows] for key in ("timed", "general", "musical", "logits")}
        np.testing.assert_allclose(self.score(**moved), self.score()[rows])

    def test_misaligned_scores_are_rejected(self):
        for changes in (
            {"timed": self.timed[:, None]}, {"timed": self.timed[:2]},
            {"general": self.general[:1]}, {"general": self.general[:, None]},
            {"musical": self.musical[:1]}, {"logits": self.logits[:2]},
            {"logits": self.logits[:, :3]},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.score(**changes)

    def test_nonfinite_scores_are_rejected(self):
        for key in ("timed", "general", "musical", "logits"):
            for bad in (np.nan, np.inf, -np.inf):
                values = getattr(self, key).copy()
                values.flat[0] = bad
                with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                    self.score(**{key: values})


class MarginTests(unittest.TestCase):
    def test_general_uses_all_rows_and_specialist_only_musical_rows(self):
        profiles, labels = _profiles()
        margins = model.Margins.fit(profiles, labels)
        self.assertEqual(margins.general.shape_fit_, (16, 3))
        self.assertEqual(margins.specialist.shape_fit_, (8, 3))

        x = StandardScaler().fit_transform(profiles)
        y, musical = labels == 3, np.isin(labels, [2, 3])
        general = SVC(C=4, class_weight={0: 1, 1: 2}).fit(x, y.astype(int))
        special = SVC(C=3, class_weight={0: 4, 1: 1}).fit(x[musical], y[musical].astype(int))
        actual = margins.predict(profiles)
        np.testing.assert_allclose(actual[0], general.decision_function(x))
        np.testing.assert_allclose(actual[1], special.decision_function(x))

    def test_positive_margins_mean_wheeze(self):
        profiles, labels = _profiles()
        general, special = model.Margins.fit(profiles, labels).predict(profiles)
        self.assertGreater(general[labels == 3].mean(), general[labels != 3].mean())
        self.assertGreater(special[labels == 3].mean(), special[labels == 2].mean())

    def test_both_musical_categories_are_required(self):
        profiles, labels = _profiles()
        for missing in (2, 3):
            keep = labels != missing
            with self.subTest(missing=missing), self.assertRaises(ValueError):
                model.Margins.fit(profiles[keep], labels[keep])


class FingerprintTests(unittest.TestCase):
    def test_memory_layout_and_byte_order_do_not_matter(self):
        value = np.arange(6, dtype="<f4").reshape(2, 3)
        expected = model._fingerprint([("a", value)])
        self.assertRegex(expected, r"\A[0-9a-f]{64}\Z")
        for same in (value.copy(), np.asfortranarray(value), value.astype(">f4")):
            self.assertEqual(model._fingerprint([("a", same)]), expected)

    def test_value_name_shape_type_and_order_matter(self):
        value = np.arange(6, dtype=np.float32)
        changed = value.copy()
        changed[-1] = np.nextafter(changed[-1], np.float32(10))
        variants = (
            [("a", value), ("b", value + 1)], [("b", value + 1), ("a", value)],
            [("a", value + 1), ("b", value)], [("a", value)], [("c", value)],
            [("a", changed)], [("a", value.reshape(2, 3))], [("a", value.astype(np.float64))],
        )
        self.assertEqual(len({model._fingerprint(v) for v in variants}), len(variants))

    def test_invalid_parameters_are_rejected(self):
        for value in (np.array([np.nan]), np.array([np.inf]), np.array(["x"]), np.array([None])):
            with self.subTest(value=value), self.assertRaises(ValueError):
                model._fingerprint([("a", value)])

    def test_margin_refit_is_stable_and_changed_data_is_visible(self):
        profiles, labels = _profiles()

        def fingerprint(x):
            return model._fingerprint(model.Margins.fit(x, labels).parameters())

        expected = fingerprint(profiles)
        self.assertEqual(fingerprint(profiles.copy()), expected)
        profiles[0, 0] += .25
        self.assertNotEqual(fingerprint(profiles), expected)

    def test_each_svm_affects_the_margin_fingerprint(self):
        profiles, labels = _profiles()
        margins = model.Margins.fit(profiles, labels)
        expected = model._fingerprint(margins.parameters())
        for svm in (margins.general, margins.specialist):
            original = svm.intercept_
            svm.intercept_ = original + 1
            self.assertNotEqual(model._fingerprint(margins.parameters()), expected)
            svm.intercept_ = original
        self.assertEqual(model._fingerprint(margins.parameters()), expected)

    def test_detector_fingerprints_isolate_the_changed_part(self):
        profiles, labels = _profiles()
        detector = model.Detector(
            [_net(1), _net(2)], model.Margins.fit(profiles, labels), [[_net(3)], [_net(4)]])
        before = detector.fingerprints()
        self.assertEqual(detector.fingerprints(), before)
        self.assertNotEqual(*before["classifiers"])

        with torch.no_grad():
            detector.classifiers[1][0].bias.add_(1)
        after = detector.fingerprints()
        self.assertEqual((after["timed"], after["margins"]), (before["timed"], before["margins"]))
        self.assertEqual(after["classifiers"][0], before["classifiers"][0])
        self.assertNotEqual(after["classifiers"][1], before["classifiers"][1])

        detector.timed.reverse()
        self.assertNotEqual(detector.fingerprints()["timed"], before["timed"])


class DetectorTests(unittest.TestCase):
    def setUp(self):
        self.profiles, self.labels = _profiles()
        self.features = model.Features(None, np.arange(16)[:, None], self.profiles)
        self.targets = mock.Mock(labels=(self.labels == 3).astype(np.int8))
        self.supplement = mock.Mock()
        self.train = np.arange(16) < 12

    def fit(self, train):
        return model.Detector.fit(
            self.supplement, self.targets, self.features, self.labels, train, "cpu")

    def test_fit_passes_only_masked_rows_to_every_part(self):
        with (mock.patch.object(model.network, "fit", side_effect=["a", "b", "c"]) as network,
              mock.patch.object(model.Margins, "fit") as margins):
            detector = self.fit(self.train)

        np.testing.assert_array_equal(self.targets.take.call_args.args[0], self.train)
        self.supplement.fit.assert_called_once_with(self.targets.take.return_value, "cpu")
        x, y = margins.call_args.args
        np.testing.assert_array_equal(x, self.profiles[:12])
        np.testing.assert_array_equal(y, self.labels[:12])
        self.assertEqual([call.args[3] for call in network.call_args_list], list(model.SEEDS))
        for call in network.call_args_list:
            np.testing.assert_array_equal(call.args[0], self.features.pixels[:12])
            np.testing.assert_array_equal(call.args[1], self.labels[:12])
            self.assertEqual(call.args[2], "cpu")
        self.assertIs(detector.timed, self.supplement.fit.return_value)
        self.assertIs(detector.margins, margins.return_value)
        self.assertEqual(detector.classifiers, ["a", "b", "c"])

    def test_held_out_profiles_do_not_change_the_margins(self):
        with mock.patch.object(model.network, "fit"):
            before = self.fit(self.train).margins
            self.features.profiles = self.profiles.copy()
            self.features.profiles[12:] = 1e6
            after = self.fit(self.train).margins
        self.assertEqual(model._fingerprint(after.parameters()),
                         model._fingerprint(before.parameters()))

    def test_invalid_masks_and_labels_stop_before_fitting(self):
        with mock.patch.object(model.network, "fit") as network:
            for train in (self.train[:-1], self.train.astype(int), np.zeros(16, dtype=bool)):
                with self.subTest(train=train), self.assertRaises(ValueError):
                    self.fit(train)
            self.targets.labels = 1 - self.targets.labels
            with self.assertRaises(ValueError):
                self.fit(self.train)
        self.supplement.fit.assert_not_called()
        network.assert_not_called()

    def test_predict_keeps_reference_and_averages_classifier_logits(self):
        timed = np.array([1., -1.])
        margins = mock.Mock()
        margins.predict.return_value = general, musical = np.array([.5, -.5]), np.array([1., 0.])
        outputs = {"a": np.zeros((2, 4)), "b": np.array([[0, 0, 0, 4.], [2, 0, 0, 0]])}
        features = model.Features("images", "pixels", "profiles")
        with (mock.patch.object(model.reference, "scores", return_value=timed) as reference,
              mock.patch.object(model.network, "predict",
                                side_effect=lambda nets, pixels: outputs[nets]) as network):
            result = model.Detector("timed", margins, ["a", "b"]).predict(features)
        self.assertEqual(tuple(result), model.MODELS)
        np.testing.assert_array_equal(result["reference"], timed)
        np.testing.assert_allclose(result["challenger"], model.combine(
            timed, general, musical, np.array([[0, 0, 0, 2.], [1, 0, 0, 0]])))
        reference.assert_called_once_with("timed", "images")
        margins.predict.assert_called_once_with("profiles")
        self.assertEqual([c.args for c in network.call_args_list], [("a", "pixels"), ("b", "pixels")])


if __name__ == "__main__":
    unittest.main()
