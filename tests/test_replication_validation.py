"""Synthetic checks of child separation, score order and cutoffs in nested validation."""

import contextlib
import io
import unittest
from types import SimpleNamespace

import numpy as np

from replication import validation
from wheeze import assessment
from wheeze.model import patient_folds

BLOCK = 4 + 5 + 1  # Inner fits for one outer group, then the fit that scores it.


class Rows:
    """Stand-in features that remember which original rows they contain."""

    def __init__(self, index):
        self.index = index

    def take(self, mask):
        return Rows(self.index[mask])


class FakeStudy(validation.Study):
    """Keep the real holdout method, replacing just the expensive fit."""

    @classmethod
    def build(cls, quiet_fits=()):
        rng = np.random.default_rng(7)
        # Four events per child. Every fourth child has no wheeze.
        child = np.repeat(np.arange(24), 4)
        y = np.array([int(j == 0 and i % 4 != 0) for i in range(24) for j in range(4)])
        order = rng.permutation(len(y))
        y, people = y[order], np.array([f"child-{i:02}" for i in child[order]])
        study = cls(None, SimpleNamespace(labels=y), Rows(np.arange(len(y))), None, people, "cpu")
        study.base = {key: 4. * y - 1 + rng.normal(size=len(y)) for key in validation.model.MODELS}
        study.quiet_fits = quiet_fits
        study.trace = []
        return study

    def fit(self, train):
        number = len(self.trace)
        entry = SimpleNamespace(train=train.copy(), rows=None, scores=None)
        self.trace.append(entry)
        noise = np.random.default_rng(1000 + number).normal(0, .2, (2, len(train)))

        def predict(features):
            if entry.rows is not None:
                raise AssertionError("A fit was used to score more than one group")
            entry.rows = features.index
            entry.scores = {key: (self.base[key] + noise[i])[entry.rows]
                            for i, key in enumerate(validation.model.MODELS)}
            if number in self.quiet_fits:
                entry.scores["challenger"] = entry.scores["challenger"] - 100
            return entry.scores

        return SimpleNamespace(predict=predict)


def run(study):
    with contextlib.redirect_stdout(io.StringIO()):
        return validation.validate(study)


def assemble(entries, size):
    """Put traced predictions back in row order, without the code under test."""
    result = {key: np.full(size, np.nan) for key in validation.model.MODELS}
    for entry in entries:
        for key, values in result.items():
            values[entry.rows] = entry.scores[key]
    return result


class NestedValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The first outer group's inner scores are all negative: no strict cutoff.
        cls.study = FakeStudy.build(quiet_fits=range(9))
        cls.report, cls.calls = run(cls.study)
        cls.blocks = [cls.study.trace[i * BLOCK:(i + 1) * BLOCK] for i in range(5)]
        cls.final = cls.study.trace[5 * BLOCK:]
        cls.outer = assemble([block[-1] for block in cls.blocks], len(cls.study.y))

    def check_partition(self, entries, pool):
        """Each pool row is held out once and fitted by all the other fits."""
        people = self.study.patients
        held = np.concatenate([entry.rows for entry in entries])
        np.testing.assert_array_equal(np.sort(held), np.flatnonzero(pool))
        for entry in entries:
            valid = np.zeros_like(pool)
            valid[entry.rows] = True
            self.assertFalse(set(people[entry.train]) & set(people[valid]))
            np.testing.assert_array_equal(entry.train, pool & ~valid)

    def test_every_fit_separates_children_at_both_levels(self):
        people = self.study.patients
        self.assertEqual(len(self.study.trace), 54)
        everyone = np.ones(len(people), dtype=bool)
        self.check_partition([block[-1] for block in self.blocks], everyone)
        for block in self.blocks:
            outer = block[-1]
            held = set(people[outer.rows])
            self.assertTrue(held)
            for entry in block[:-1]:
                self.assertFalse(held & set(people[entry.train]))
                self.assertFalse(held & set(people[entry.rows]))
            self.check_partition(block[:4], outer.train)
            self.check_partition(block[4:9], outer.train)
        self.check_partition(self.final, everyone)

    def test_outer_cutoffs_use_only_scores_and_labels_from_the_pool(self):
        y = self.study.y
        for block, record in zip(self.blocks, self.report["outer_folds"], strict=True):
            pool = block[-1].train
            inner = {n: {key: z[pool] for key, z in assemble(entries, len(y)).items()}
                     for n, entries in ((4, block[:4]), (5, block[4:9]))}
            cuts, guard = validation.fit_cutoffs(y[pool], inner)
            self.assertEqual(record["cutoffs"], cuts)
            self.assertEqual(record["guard"], guard)

    def test_held_out_predictions_and_calls_keep_the_original_order(self):
        study, report = self.study, self.report
        expected = {key: {rule: np.zeros(len(study.y), dtype=bool) for rule in validation.RULES}
                    for key in validation.model.MODELS}
        for block, record in zip(self.blocks, report["outer_folds"], strict=True):
            entry = block[-1]
            self.assertTrue((np.diff(entry.rows) > 0).all())
            self.assertEqual(record["held"]["events"], len(entry.rows))
            self.assertEqual(record["held"]["children"], len(set(study.patients[entry.rows])))
            for key, rules in expected.items():
                for rule, mask in rules.items():
                    cut = record["cutoffs"][key][rule]
                    if cut is not None:
                        mask[entry.rows] = entry.scores[key] >= cut
                self.assertEqual(
                    record["held_results"][key]["prediction_sha256"],
                    assessment.prediction_digest(
                        entry.scores[key], {r: m[entry.rows] for r, m in rules.items()}),
                )
        for key, rules in expected.items():
            for rule, mask in rules.items():
                np.testing.assert_array_equal(self.calls[key][rule], mask)
            self.assertEqual(report["nested"][key]["prediction_sha256"],
                             assessment.prediction_digest(self.outer[key], rules))

    def test_final_calibration_reuses_the_outer_scores(self):
        rows = {4: assemble(self.final, len(self.study.y)), 5: self.outer}
        cuts, guard = validation.fit_cutoffs(self.study.y, rows)
        self.assertEqual(self.report["calibration_cutoffs"], cuts)
        self.assertEqual(self.report["guard"], guard)
        for n, scores in rows.items():
            calls = validation.decisions(scores, cuts)
            for key in validation.model.MODELS:
                self.assertEqual(self.report["calibration"][str(n)][key]["prediction_sha256"],
                                 assessment.prediction_digest(scores[key], calls[key]))

    def test_unavailable_strict_cutoff_only_silences_its_own_group(self):
        cutoffs = [r["cutoffs"]["challenger"]["strict"] for r in self.report["outer_folds"]]
        self.assertIsNone(cutoffs[0])
        self.assertTrue(all(cut is not None for cut in cutoffs[1:]))
        strict, primary = (self.calls["challenger"][rule] for rule in ("strict", "primary"))
        silent = self.blocks[0][-1].rows
        self.assertFalse(strict[silent].any())
        self.assertTrue(primary[silent].any())
        for block in self.blocks[1:]:
            self.assertTrue(strict[block[-1].rows].any())
        held = self.report["outer_folds"][0]["held_results"]["challenger"]["decisions"]["strict"]
        self.assertEqual(held["calls"], 0)
        self.assertEqual(held["confusion"]["fn"], int(self.study.y[silent].sum()))

    def test_outer_groups_match_the_shared_patient_assignment(self):
        folds = patient_folds(self.study.y, self.study.patients, 5)
        for i, block in enumerate(self.blocks):
            np.testing.assert_array_equal(block[-1].rows, np.flatnonzero(folds == i))

    def test_holdout_rejects_bad_groups_before_fitting(self):
        study = FakeStudy.build()
        valid = study.patients == study.patients[0]
        overlap = ~valid
        overlap[np.flatnonzero(valid)[0]] = True
        for train, held in ((overlap, valid), (~valid, np.zeros_like(valid)),
                            (np.zeros_like(valid), valid), ((~valid).astype(int), valid),
                            (~valid[1:], valid)):
            with self.assertRaisesRegex(ValueError, "no shared patients"):
                study.holdout(train, held)
        self.assertEqual(study.trace, [])

    def test_one_score_cannot_be_broadcast_over_an_entire_fold(self):
        study = FakeStudy.build()
        valid = study.patients == study.patients[0]
        wrong = {name: np.ones(1) for name in validation.model.MODELS}
        study.fit = lambda train: SimpleNamespace(predict=lambda features: wrong)
        with self.assertRaisesRegex(ValueError, "one score"):
            study.holdout(~valid, valid)


def fit(y, a, b=None):
    """Use the same scores for both models and, by default, both assignments."""
    a = np.array(a, dtype=float)
    b = a if b is None else np.array(b, dtype=float)
    return validation.fit_cutoffs(
        np.array(y), {n: dict.fromkeys(validation.model.MODELS, z) for n, z in ((4, a), (5, b))})


class CutoffTests(unittest.TestCase):
    def test_strict_floor_is_not_lost_to_float32_rounding(self):
        z = np.array([1., 1., 2.], dtype=np.float32)
        rows = dict.fromkeys(validation.model.MODELS, z)
        cuts, _ = validation.fit_cutoffs(np.array([0, 1, 1]), {4: rows, 5: rows})
        masks = validation.decisions(rows, cuts)
        self.assertEqual(masks["challenger"]["strict"].tolist(), [False, False, True])

    def test_strict_excludes_a_wheeze_tied_with_the_highest_negative(self):
        y, scores = [0, 0, 1, 1], np.array([0., 1, 1, 2])
        cuts, guard = fit(y, scores)
        self.assertEqual(guard, {"maximum_negative": 1, "margin": 0, "events_for_margin": 4})
        self.assertEqual(cuts["challenger"], {"primary": 1, "strict": np.nextafter(1, 2)})
        self.assertEqual(cuts["reference"], {"primary": 1, "strict": 2})
        calls = validation.decisions(dict.fromkeys(validation.model.MODELS, scores), cuts)
        for rules in calls.values():
            self.assertEqual(rules["primary"].tolist(), [False, True, True, True])
            self.assertEqual(rules["strict"].tolist(), [False, False, False, True])

    def test_strict_is_unavailable_when_the_best_wheeze_is_tied(self):
        cuts, _ = fit([0, 0, 1, 1], [0, 2, 1, 2])
        for rules in cuts.values():
            self.assertIsNone(rules["strict"])
            self.assertTrue(np.isfinite(rules["primary"]))

    def test_equal_f1_prefers_the_higher_cutoff_and_strict_is_no_lower(self):
        # Cutoffs 4 and 1 both have F1 = 2/3. The bare guard would allow 3 + epsilon.
        cuts, _ = fit([1, 0, 0, 1], [4, 3, 2, 1])
        self.assertEqual(cuts["challenger"], {"primary": 4, "strict": 4})

    def test_margin_ignores_easy_negatives_and_raises_the_cutoff(self):
        y = [0, 0, 1, 1, 1, 1]
        a, b = [-5, 1, 3, 4, 10, 10], [-50, 1, 3, 8, 14, 10]
        for first, second in ((a, b), (b, a)):
            cuts, guard = fit(y, first, second)
            self.assertEqual(guard, {"maximum_negative": 1, "margin": 4, "events_for_margin": 5})
            self.assertEqual(cuts["challenger"], {"primary": 3, "strict": 5})
            self.assertEqual(cuts["reference"]["strict"], 3)

    def test_highest_negative_may_come_from_either_assignment(self):
        for a, b in (([0, 9, 9], [2, 9, 9]), ([2, 9, 9], [0, 9, 9])):
            cuts, guard = fit([0, 1, 1], a, b)
            self.assertEqual(guard["maximum_negative"], 2)
            self.assertEqual(guard["margin"], 1)
            self.assertEqual(cuts["challenger"]["strict"], 9)

    def test_margin_includes_a_score_of_exactly_zero(self):
        below = np.nextafter(0, -1)
        _, guard = fit([0, 0, 1], [below, 0, 3], [-7, -2, 3])
        self.assertEqual(guard["events_for_margin"], 2)
        self.assertEqual(guard["margin"], 1.5)

    def test_both_assignments_need_a_wheeze_above_the_guard(self):
        a, b = [0, 1, 2], [0, 1, 10]
        for first, second in ((a, b), (b, a)):
            cuts, guard = fit([0, 1, 1], first, second)
            self.assertEqual(guard["margin"], 4)
            self.assertIsNone(cuts["challenger"]["strict"])
            self.assertIsNotNone(cuts["reference"]["strict"])

    def test_all_negative_scores_have_no_margin_or_strict_cutoff(self):
        cuts, guard = fit([0, 1, 1], [-9, -2, -1])
        self.assertEqual(guard, {"maximum_negative": -9, "margin": None, "events_for_margin": 0})
        self.assertEqual(cuts["challenger"], {"primary": -2, "strict": None})

    def test_incomplete_scores_are_rejected(self):
        with self.assertRaises(ValueError):
            fit([0, 1, 1], [0, np.nan, 2])


class DecisionTests(unittest.TestCase):
    def setUp(self):
        self.scores = dict.fromkeys(validation.model.MODELS, np.array([-1., 0, 1]))
        self.cuts = {key: {"primary": 0., "strict": 1.} for key in validation.model.MODELS}

    def test_cutoffs_are_inclusive_and_missing_strict_makes_no_calls(self):
        self.cuts["challenger"]["strict"] = None
        calls = validation.decisions(self.scores, self.cuts)
        self.assertEqual(calls["reference"]["strict"].tolist(), [False, False, True])
        self.assertEqual(calls["challenger"]["primary"].tolist(), [False, True, True])
        self.assertEqual(calls["challenger"]["strict"].dtype, bool)
        self.assertEqual(calls["challenger"]["strict"].tolist(), [False] * 3)

    def test_only_strict_may_be_missing(self):
        for rule, value in (("primary", None), ("primary", np.nan),
                            ("strict", np.nan), ("strict", np.inf)):
            cuts = {**self.cuts, "challenger": {**self.cuts["challenger"], rule: value}}
            with self.subTest(rule=rule, value=value), self.assertRaisesRegex(ValueError, "threshold"):
                validation.decisions(self.scores, cuts)

    def test_invalid_scores_are_rejected_even_without_a_strict_cutoff(self):
        self.cuts["challenger"]["strict"] = None
        for values in (np.array([0, np.nan, 1]), np.array([0, np.inf, 1]), np.zeros((3, 1))):
            with self.assertRaisesRegex(ValueError, "finite event scores"):
                validation.decisions({**self.scores, "challenger": values}, self.cuts)


if __name__ == "__main__":
    unittest.main()
