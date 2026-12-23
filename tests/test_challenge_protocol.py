"""No novel result can advance on the strength of just one partition."""

from copy import deepcopy
from contextlib import redirect_stderr
import hashlib
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from followup import development, experiment, nested, record
from followup.__main__ import main, read_record
from wheeze import assessment


def matrix(tp, fp):
    return {"tp": tp, "fp": fp, "tn": 6 - fp, "fn": 4 - tp}


def two_passes():
    population = dict(cycles=50, positive_cycles=20, patients=10, patients_with_wheeze=5)
    report = {"training": {"icbhi_train": population}}
    parts = []
    for seed in nested.SEEDS:
        counts = {"transfer": matrix(2, 2), "detection": matrix(3, 1), "precision": matrix(1, 0)}
        fold = {"patients": 2, "patients_with_wheeze": 1, "cycles": 10, "positives": 4,
                "outcomes": counts}
        totals = {k: {cell: n * 5 for cell, n in c.items()} for k, c in counts.items()}
        folds = [dict(deepcopy(fold), base_selection_sha256=f"{seed * 10 + i:064x}") for i in range(5)]
        parts.append({"seed": seed, "folds": folds, "decision_sha256": f"{seed:064x}",
                      "metrics": totals, "pass": dict(detection=True, precision=True)})
    report["nested"] = {"partitions": parts, "eligible": dict(detection=True, precision=True)}
    return report


class ChallengeProtocol(unittest.TestCase):
    def test_reject_ineligible_or_incomplete_record_before_preparing_data(self):
        with TemporaryDirectory() as tmp, patch("followup.__main__.device_for") as device:
            p = Path(tmp) / "record.json"

            def reject(document, error):
                p.write_text(json.dumps(document))
                digest = hashlib.sha256(p.read_bytes()).hexdigest()
                args = ["followup", "--output-dir", tmp, "--evaluate", str(p),
                        "--expect-training", digest]
                stderr = StringIO()
                with patch("sys.argv", args), redirect_stderr(stderr), self.assertRaises(SystemExit):
                    main()
                self.assertIn(error, stderr.getvalue())
                self.assertFalse((p.parent / "challenge.json").exists())
                device.assert_not_called()

            r = {**two_passes(), "sources_sha256": record.sources()}
            reject({"sources_sha256": r["sources_sha256"]}, "complete training record")
            reject({**r, "sources_sha256": {}}, "complete training record")
            a, b = r["nested"]["partitions"]
            for fold in a["folds"]:
                c = fold["outcomes"]
                c["detection"], c["precision"] = c["transfer"], matrix(0, 0)
            for k in ("precision", "detection"):
                a["metrics"][k] = {cell: n * 5 for cell, n in c[k].items()}
                a["pass"][k] = r["nested"]["eligible"][k] = False
            self.assertTrue(all(b["pass"].values()))
            reject(r, "Neither candidate passed both partitions")

    def test_training_drift_stops_before_refit_or_test_read(self):
        study = Mock()
        screen = {"precision_finalist": "robust", "base_selection_sha256": "old", "settings": {}}
        fit = SimpleNamespace(views={}, cuts={}, digest="new")
        with (patch("followup.experiment.check_record", return_value={"detection": True}),
              patch("followup.training.cross_fit", return_value=fit),
              patch("followup.rules.fit", return_value={}),
              patch("followup.experiment.read_cycles") as read):
            with self.assertRaisesRegex(ValueError, "locked calibration"):
                experiment.evaluate(study, {}, "cpu", {"screen": screen}, "sha", None, [])
            study.refit.assert_not_called()
            read.assert_not_called()

    def test_digest_binds_training_bytes_before_evaluation(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "record.json"
            p.write_text(json.dumps(two_passes()))
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            self.assertEqual(read_record(p, digest), two_passes())
            p.write_bytes(p.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                read_record(p, digest)

    def test_reject_base_drift_before_comparative_scores(self):
        study = SimpleNamespace(cycles=SimpleNamespace(signals=[]))
        other = SimpleNamespace(digest="0" * 64)
        with (patch("followup.training.cross_fit", return_value=other),
              patch("followup.development.stress") as score):
            with self.assertRaisesRegex(ValueError, "calibration changed"):
                development.run(study, Path("."), "cpu")
            score.assert_not_called()

    def test_clean_refit_mismatch_stops_the_channel_check(self):
        ref = SimpleNamespace(scores=SimpleNamespace(primary=np.ones(3)))
        diff = SimpleNamespace(scores=SimpleNamespace(primary=np.zeros(3)))
        fit = SimpleNamespace(folds=None, correction=None, views={"grouped": ref})
        x = SimpleNamespace(signals=[], stems=[], bounds=[])
        with (patch("followup.training.refit_grouped", return_value=[]),
              patch("followup.training.score", return_value=diff),
              patch("followup.channel.altered") as alter):
            with self.assertRaisesRegex(ValueError, "Clean stress replay"):
                development.stress(SimpleNamespace(cycles=x), Path("."), "cpu", fit, ["ridge"])
            alter.assert_not_called()

    def test_false_claim_cannot_hide_a_single_false_call(self):
        report = two_passes()
        self.assertEqual(experiment.eligible(report), dict(detection=True, precision=True))
        record = report["nested"]
        second = record["partitions"][1]
        second["folds"][1]["outcomes"]["precision"] = matrix(1, 1)
        with self.assertRaisesRegex(ValueError, "counts differ"):
            experiment.eligible(report)
        second["metrics"]["precision"].update(fp=1, tn=29)
        with self.assertRaisesRegex(ValueError, "per-partition decision"):
            experiment.eligible(report)
        second["pass"]["precision"] = False
        with self.assertRaisesRegex(ValueError, "joint eligibility"):
            experiment.eligible(report)
        record["eligible"]["precision"] = False
        self.assertEqual(experiment.eligible(report), dict(detection=True, precision=False))

    def test_empty_or_incomplete_partitions_fail(self):
        empty = {"transfer": matrix(2, 1), "detection": matrix(3, 2), "precision": matrix(0, 0)}
        self.assertEqual(nested.outcome(empty), dict(detection=False, precision=False))
        r = two_passes()
        r["nested"]["partitions"][1]["folds"].pop()
        with self.assertRaisesRegex(ValueError, "support"):
            experiment.eligible(r)
        r["nested"]["partitions"].pop()
        with self.assertRaisesRegex(ValueError, "partitions"):
            experiment.eligible(r)

    def test_reused_fit_or_renamed_partition_is_rejected(self):
        r = two_passes()
        a, b = r["nested"]["partitions"]
        b["folds"][2] = deepcopy(a["folds"][4])
        with self.assertRaisesRegex(ValueError, "repeated"):
            experiment.eligible(r)
        b.update(deepcopy(a), seed=b["seed"])
        with self.assertRaisesRegex(ValueError, "repeated"):
            experiment.eligible(r)

    def test_rejected_candidates_do_not_run(self):
        row, settings = Mock(), {"base": {}, "detection": {}}
        with (patch("followup.rules.strict") as strict,
              patch("followup.rules.rescue_score", return_value=np.zeros(2))):
            calls = experiment._test_calls(row, settings, {"detection": True, "precision": False})
            self.assertEqual(set(calls), {"detection"})
            strict.assert_not_called()

    def test_zero_observed_errors_still_allow_patient_risk(self):
        patients = np.repeat(np.arange(6), 2)
        y = np.tile([0, 1], 6)
        data = SimpleNamespace(y=y, patients=patients)
        report = assessment.assess(data, (y == 1) & (patients < 2), repeats=100)
        self.assertIsNone(report["bootstrap"]["percentile_95"]["precision"])
        upper = report["any_false_alarm_per_patient_upper_95"]["patients_with_calls"]
        self.assertAlmostEqual(upper, 1 - 0.05 ** 0.5)
