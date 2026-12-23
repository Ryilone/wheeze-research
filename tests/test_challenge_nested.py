"""Run the actual refitting procedure with cheap fits that remember their training rows."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from followup import acoustics, nested, rules, training
from wheeze import confirm, detector, event_images, evidence, joint, phase, temporal
from wheeze.data import CycleSet
from wheeze.time_validation import Cohort
from wheeze.timing import Targets

N, M = 40, 30  # Cycles and SPRSound events, two per person. Event rows start at 1000.
PEOPLE, CHILDREN = np.arange(20).repeat(2), np.arange(15).repeat(2)
# Calling every cycle makes any use in place of the inner settings obvious.
CUTS = dict.fromkeys(("primary", "phase", "transfer_primary", "transfer_high", "transfer_strict"), -99)
FROZEN = {"base": CUTS, "detection": None, "precision_family": "ridge", "precision": None,
          "timed_control": None, "transfer_control": None}


def images(signals, names=None):
    # Trimming removes 400 samples, so each length still identifies its row.
    edges = np.array([np.linspace(0, len(x), 49, dtype=int) for x in signals])
    return event_images.Images(np.array([(len(x) % 400, x.mean()) for x in signals]), edges)


def features(signals):
    rows, values = images(signals).pixels.T
    return detector.Inputs(values[:, None] * np.linspace(1, 2, 54), {"row": list(rows)})


def support(signals, *args, **kwargs):
    values = np.array([0.75 / (1 + np.exp(-x.mean())) for x in signals])
    return phase.Confirmation(values, values, values[:, None].repeat(48, axis=1))


def study(altered=(), altered_events=()):
    """Twelve people have a wheeze. Alter chosen rows in every input and label."""
    rng = np.random.default_rng(5)
    y, events = (PEOPLE < 12) * (np.arange(N) % 2), np.arange(M) % 2
    values, sounds = 6 * y - 3 + rng.normal(0, 0.8, N), 3 * events - 1.5 + rng.normal(size=M)
    for labels, z, rows in ((y, values, list(altered)), (events, sounds, list(altered_events))):
        labels[rows], z[rows] = 1 - labels[rows], 5 - 3 * z[rows]
    signals = [np.full(800 + i, z) for i, z in enumerate(values)]
    devices = np.array(["A", "B", "C"])[PEOPLE % 3]
    stems = np.array([f"{p}_1b1_Al_sc_{d}" for p, d in zip(PEOPLE, devices)])
    bounds = np.array([(i % 2, i % 2 + 0.9) for i in range(N)])
    external = event_images.Images(np.column_stack([1000 + np.arange(M), sounds]),
                                   np.tile(np.arange(49), (M, 1)))
    return confirm.Study(
        CycleSet(signals, stems, bounds, PEOPLE, devices, y, np.zeros(N, int)), features(signals),
        support(signals).harmonic / 25, object(),
        Cohort(Targets(images(signals), y, np.zeros((N, 4, 48))), PEOPLE), object(),
        Cohort(Targets(external, events, np.zeros((M, 4, 48))), CHILDREN),
        support(signals), (support(signals), support(signals)), CHILDREN % 4 > 0)


class NestedTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        self.study, self.log = study(), []

        def model(*tables):
            self.log.append({int(i) for ids, _, _ in tables for i in ids})
            # Every training value and label shifts the resulting scores.
            shift = sum(0.1 * float(np.mean(v * (1 + y))) for _, v, y in tables)
            return SimpleNamespace(rows=self.log[-1], shift=shift, components=lambda x: dict.fromkeys(
                ("periodicity", "contrast", "compressed", "joint"), x.periodic[:, 0] + shift))

        def table(t):
            return (*t.pixels.numpy().T, t.labels.numpy())

        def predict(fitted, pixels):
            z = pixels[:, 1] + fitted.shift
            return np.stack([z, -z, -z, z], axis=1)[:, :, None].repeat(48, axis=2).astype(np.float32)

        for module, name, fake in (
            (joint, "fit", lambda x, y, *_: model((x.images["row"], x.periodic[:, 0], y))),
            (temporal, "fit", lambda a, _, b, **k: model(table(a), table(b))),
            (temporal, "fit_external", lambda _, b: model(table(b))), (temporal, "predict", predict),
            (event_images, "transform", images), (detector, "transform", features),
            (phase, "measure", support), (acoustics, "ridge", lambda x: 0.6 + 0.1 * np.tanh(x.mean())),
            (evidence, "quiet_rates", lambda signals, _: support(signals).harmonic / 25),
        ):
            self.enterContext(patch.object(module, name, fake))

    def assert_complete(self, result):
        rows = [*result["metrics"].values(), *result["with_full_training_settings"].values()]
        rows += [c for k, v in result["sensitivity"].items() if not k.startswith("tone_")
                 for c in v.values()]
        self.assertEqual({(c["tp"] + c["fn"], c["tn"] + c["fp"]) for c in rows}, {(12, 28)})

    def test_missing_decisions_cannot_become_negative_predictions(self):
        validation = np.arange(6) < 3
        store = {}
        masks = {k: np.ones(3, bool) for k in nested.RULES}
        nested._record(store, validation, masks)
        with self.assertRaisesRegex(ValueError, "binary decision"):
            nested._record(store, ~validation, {**masks, "precision": np.array([1, 0, 0])})
        del masks["precision"]
        for previous in ({}, store):
            with self.assertRaisesRegex(ValueError, "Incomplete rule"):
                nested._record(previous, ~validation, masks)

    def test_every_fit_excludes_both_held_groups_and_probes_reuse_the_fold(self):
        calls, expected, groups = [], [], self.study.sprsound.folds(5)

        def score(signals, stems, bounds, *fitted, original=training.score, **kwargs):
            calls.append((self.log[:], [len(s) % 400 for s in signals], *fitted))
            self.log.clear()
            return original(signals, stems, bounds, *fitted, **kwargs)
        with (patch.object(training, "score", score),
              patch.object(rules, "decide", wraps=rules.decide) as decide):
            result = nested.run(self.study, "cpu", {"settings": FROZEN})
        # Fits precede only the clean score of a fold. The first partition adds 11 probes.
        starts = [i for i, call in enumerate(calls) if call[0]] + [len(calls)]
        self.assertEqual(starts, [0, 12, 24, 36, 48, 60, 61, 62, 63, 64, 65])
        for i, (start, stop) in enumerate(zip(starts, starts[1:])):
            (fits, held, models, correction), *probes = calls[start:stop]
            cycles = set(np.flatnonzero(~np.isin(PEOPLE, PEOPLE[held])))
            events = set(1000 + np.flatnonzero(groups != i % 5))
            self.assertTrue(all(rows <= cycles | events for rows in fits))
            self.assertEqual([m.rows for m in models[0]], [cycles, cycles | events])
            self.assertEqual(correction.snapshots.rows, {r for r in events if CHILDREN[r - 1000] % 4})
            self.assertTrue(all(r == held and m is models and c is correction for _, r, m, c in probes))
            settings = result["partitions"][i // 5]["folds"][i % 5]["settings"]
            self.assertTrue(settings["detection"] and settings["precision"])  # Not vacuous.
            expected += [settings, FROZEN] + [settings] * len(probes)
        self.assertEqual([id(c.args[1]) for c in decide.call_args_list], [id(s) for s in expected])
        for part, group in zip(result["partitions"], (starts[:5], starts[5:-1]), strict=True):
            self.assertEqual(sorted(row for i in group for row in calls[i][1]), list(range(N)))
            self.assert_complete(part)

    def test_held_labels_and_sounds_cannot_change_any_selection(self):
        valid, external = np.isin(PEOPLE, [0, 5, 13]), CHILDREN < 3
        ridge = np.where(valid, np.nan, 0.6)  # Any use of a held value raises an error.

        def choices(*altered):
            row = nested._fold(study(*altered), "cpu", valid, external, FROZEN, ridge, False)[0]
            return row["base_selection_sha256"], row["settings"]
        clean = choices()
        self.assertEqual(choices(np.flatnonzero(valid), np.flatnonzero(external)), clean)
        self.assertNotEqual(choices([3])[0], clean[0])  # One training row from either source matters.
        self.assertNotEqual(choices([], [29])[0], clean[0])

    def test_unavailable_cutoffs_retain_every_cycle(self):
        missing = iter([list(CUTS), ["primary"], [], [], []])

        def select(*args, original=training.confirm_validation.select):
            result = original(*args)
            return {**result, "cutoffs": result["cutoffs"] | dict.fromkeys(next(missing))}
        with (patch.object(training.confirm_validation, "select", select),
              patch.object(rules, "choose_ridge", return_value=None)):
            result = nested._partition(self.study, "cpu", FROZEN, np.ones(N), nested.SEEDS[0])
        self.assert_complete(result)
        first, second = (r["outcomes"] for r in result["folds"][:2])
        self.assertFalse(any(c["tp"] + c["fp"] for c in [*first.values(), second["timed"]]))
        self.assertGreater(second["transfer"]["tp"], 0)
        self.assertEqual(second["detection"], second["transfer"])
        self.assertEqual(result["metrics"]["precision"]["fn"], 12)

    def test_each_objective_needs_both_partitions(self):
        for passes in ((True, False), (False, True)):
            rows = [{"pass": {"detection": ok, "precision": True}} for ok in passes]
            with patch.object(nested, "_partition", side_effect=rows):
                result = nested.run(self.study, "cpu", {"settings": {"precision_family": "robust"}})
            self.assertEqual(result["eligible"], {"detection": False, "precision": True})

    def test_grouped_refits_score_each_row_out_of_fold(self):
        x, fit = self.study.cycles, training.cross_fit(self.study, "cpu")
        models = training.refit_grouped(self.study, "cpu", fit)
        for shift in (0, 1):  # Using another fold's model must change the scores.
            row = training.score(x.signals, x.stems, x.bounds, models, fit.correction,
                                 folds=(fit.folds + shift) % 5)
            clean = fit.views["grouped"].scores.primary
            self.assertEqual(np.array_equal(row.scores.primary, clean), not shift)
