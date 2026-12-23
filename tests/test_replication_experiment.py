"""The acquisition and evaluation commands must fail closed before labels are used."""

import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from replication import __main__ as cli
from replication import experiment, record, releases


def _digest(index):
    return f"{index:064x}"


class RecordTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.out = Path(directory.name)

    def test_record_pins_the_exact_bytes_and_refuses_to_overwrite(self):
        name, value = record.TRAINING, {"b": 2, "a": 1}
        with contextlib.redirect_stdout(io.StringIO()):
            digest = record.save(self.out, name, value)
        self.assertEqual(record.read(self.out, name, digest), value)
        with self.assertRaises(FileExistsError):
            record.save(self.out, name, {})
        with self.assertRaises(ValueError):
            record.read(self.out, name, _digest(0))
        with self.assertRaises(ValueError):
            record.save(self.out, record.RECEIPT, {}, expected=_digest(1))
        self.assertFalse((self.out / record.RECEIPT).exists())
        (self.out / name).write_bytes(b'{"a":1,"a":1,"b":2}')
        with self.assertRaisesRegex(ValueError, "encoding"):
            record.read(self.out, name)

    def test_fetch_refuses_mismatched_training_before_network(self):
        with contextlib.redirect_stdout(io.StringIO()):
            record.save(self.out, record.TRAINING, {})
        opts = cli._parser().parse_args(["fetch", "--output-dir", str(self.out),
                                         "--expect-training", _digest(1)])
        with patch.object(cli.acquire, "verify") as network, self.assertRaises(ValueError):
            cli.run(opts)
        network.assert_not_called()

    def test_all_stages_refuse_to_replace_an_evaluation(self):
        (self.out / record.RESULT).touch()
        for stage in ("train", "fetch", "evaluate"):
            args = SimpleNamespace(stage=stage, output_dir=self.out)
            with self.assertRaisesRegex(ValueError, "Existing study output"):
                cli.run(args)

    def test_receipt_requires_all_years(self):
        for bad in ({}, {"2023": _digest(1)}, dict.fromkeys(record.YEARS, "partial")):
            with self.assertRaises(ValueError):
                record.receipt({}, bad)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.out = Path(self.stack.enter_context(TemporaryDirectory()))
        self.content = {k: _digest(int(k)) for k in record.YEARS}
        self.training = {
            "earlier": {}, "environment": {"device": "cpu"},
            "parameters_sha256": {"mock": _digest(1)}, "cutoffs": {},
        }
        self.receipt = record.receipt(self.training, self.content)
        self.model = Mock()
        self.model.fingerprints.return_value = self.training["parameters_sha256"]
        self.groups = {int(k): [k] for k in record.YEARS}
        self.scored = []
        self.labels = []

        def stub(obj, attr, **options):
            return self.stack.enter_context(patch.object(obj, attr, **options))

        stub(record, "check_plan")
        stub(experiment, "_environment", return_value={"device": "cpu"})
        self.prepare = stub(experiment.validation.Study, "prepare")
        stub(experiment, "_refit", return_value=(self.model, "original"))
        self.verify = stub(experiment.acquire, "verify", return_value=(self.groups, self.content))
        stub(experiment.fetch_spr, "verify_cohort", return_value=SimpleNamespace(rows=[]))
        stub(releases, "prior_waves", return_value=set())
        stub(releases, "load", side_effect=self.batch)
        stub(experiment, "_score", side_effect=self.score)
        stub(releases, "outcomes", side_effect=self.outcomes)
        stub(experiment.results, "summarize", side_effect=self.summarize)

    def batch(self, directory, rows, seen):
        self.scored.extend(rows)
        self.assertFalse(self.labels)
        return releases.Batch(releases.Inputs([np.zeros(2)], np.array([0])),
                              np.array([int(rows[0])]), {"events": 1})

    def score(self, model, inputs, cuts):
        self.assertIsInstance(inputs, releases.Inputs)
        self.assertEqual(set(vars(inputs)), {"signals", "recordings"})
        z = dict.fromkeys(experiment.model.MODELS, np.array([.25]))
        rules = {"primary": np.array([True]), "strict": np.array([False])}
        return z, dict.fromkeys(experiment.model.MODELS, rules)

    def outcomes(self, directory, rows):
        self.assertEqual(tuple(self.scored), record.YEARS)
        saved = record.read(self.out, record.PREDICTIONS)
        self.assertEqual(tuple(saved["years"]), record.YEARS)
        self.labels.extend(rows)
        return np.array(["Normal"]), np.array([0])

    @staticmethod
    def summarize(predictions, labels):
        return {"predictions_sha256": next(iter(predictions.values())).fingerprints()}

    def evaluate(self, **options):
        return experiment.evaluate(self.out, self.out, "cpu", self.training, self.receipt,
                                   self.out, **options)

    def test_predictions_for_all_three_years_precede_the_first_label(self):
        report = self.evaluate()
        self.assertEqual(tuple(self.labels), record.YEARS)
        locked = record.read(self.out, record.PREDICTIONS)
        self.assertEqual(report["prediction_record_sha256"], record.fingerprint(locked))
        for year in record.YEARS:
            self.assertEqual(locked["years"][year]["predictions_sha256"],
                             report["years"][year]["predictions_sha256"])

    def test_changed_weights_stop_before_reading_any_later_file(self):
        self.model.fingerprints.return_value = {"mock": _digest(2)}
        with self.assertRaisesRegex(ValueError, "parameters"):
            self.evaluate()
        self.verify.assert_not_called()
        self.assertEqual(self.labels, [])

    def test_changed_environment_stops_before_refitting(self):
        self.training["environment"] = {}
        with self.assertRaisesRegex(ValueError, "Environment"):
            self.evaluate()
        self.prepare.assert_not_called()

    def test_changed_inputs_stop_before_prediction(self):
        self.verify.return_value = self.groups, dict.fromkeys(record.YEARS, _digest(2))
        with self.assertRaisesRegex(ValueError, "Input bytes"):
            self.evaluate()
        self.assertEqual(self.scored, [])

    def test_wrong_replay_digest_stops_before_looking_at_outcomes(self):
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            self.evaluate(expected=_digest(3))
        self.assertEqual(tuple(self.scored), record.YEARS)
        self.assertFalse(self.labels)
        self.assertFalse((self.out / record.PREDICTIONS).exists())

    def test_changed_prediction_is_rejected_after_scoring(self):
        with patch.object(experiment.results, "summarize", return_value={"predictions_sha256": {}}):
            with self.assertRaisesRegex(ValueError, "Predictions changed"):
                self.evaluate()
