"""Exercise the verifier on small CPU-only spy reports and altered copies."""

import unittest
from copy import deepcopy
from unittest.mock import patch

from examples.verify_confirmation import _risk_limit, verify
from tests import test_confirm_cli as spy


def _reports(unavailable=False):
    fixture = spy.SyntheticCLI()
    try:
        fixture.setUp()
        if unavailable:
            fixture.no_event_cut = True

            def saturated(*args, **kwargs):
                support = spy.support(*args, **kwargs)
                if kwargs.get("control"):
                    support.harmonic.fill(1)
                return support

            fixture.enterContext(patch.object(spy.phase, "measure", saturated))
        fixture.invoke("--stress-test")
        fixture.invoke()
        return tuple(spy.as_json((fixture.output / f"confirmation{suffix}.json").read_text())
                     for suffix in ("_stress", ""))
    finally:
        fixture.doCleanups()


class VerifyConfirmation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pair = _reports()
        cls.missing = _reports(unavailable=True)

    def reject(self, cases, *, pair=None):
        for path, replacement in cases.items():
            with self.subTest(path=path):
                train, test = deepcopy(pair or self.pair)
                report, *keys, field = path.split(".")
                obj = train if report == "training" else test
                for k in keys:
                    obj = obj[int(k)] if isinstance(obj, list) else obj[k]
                self.assertIn(field, obj)
                obj[field] = replacement
                with self.assertRaises(ValueError):
                    verify(train, test)

    def test_selection_and_overlap(self):
        verify(*self.pair)
        self.reject({"test.validation.cutoffs.phase": 0.75, "test.icbhi.patient_overlap": 1,
                     "test.sprsound.patient_overlap": 1, "test.icbhi_train.patients": 3,
                     "test.icbhi.ranking.average_precision": 101,
                     "test.sprsound.ranking.roc_auc": float("nan"),
                     "test.icbhi.predictions_sha256": "partial",
                     "test.sprsound.test.recordings_with_events": 0,
                     "test.sprsound.test.recordings": False})
        train, test = deepcopy(self.pair)
        train["icbhi"] = test["icbhi"]
        with self.assertRaisesRegex(ValueError, "training-only"):
            verify(train, test)
        del train["icbhi"]
        for report in (train, test):
            report["validation"]["selection_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            verify(train, test)

    def test_decisions_and_goals(self):
        row = "test.icbhi.decisions.primary."
        self.reject({row + "calls": False, row + "metrics.f1": -1,
                     row + "goal_vs_transfer.higher_recall": False,
                     row + "goal_vs_transfer_rerun.higher_recall": True,
                     row + "by_device.A.confusion.fp": -1, row + "by_crackle.absent.confusion.tp": -1,
                     row + "change_from_reference.accuracy": 2,
                     "test.icbhi.frozen_transfer_reference.tp": 0, "test.icbhi.previous_reproduced": True,
                     "test.icbhi.goal.deciding_rule": "strict", "test.icbhi.previous.confusion.fn": 1.5,
                     "test.icbhi.precision_target.deciding_rule": "primary",
                     "test.icbhi.decisions.primary.changed_calls.new_detections": 1,
                     "test.provenance.device": "different", "test.timing_disagreements": {},
                     "test.sprsound.decisions.primary.by_event_type.Wheeze.events": 0})
        train, test = deepcopy(self.pair)
        kinds = test["sprsound"]["decisions"]["primary"]["by_event_type"]
        kinds["Wheeze"]["calls"] -= 1
        kinds["Normal"]["calls"] += 1
        with self.assertRaisesRegex(ValueError, "Subgroup totals"):
            verify(train, test)

    def test_unavailable_and_empty_rules(self):
        verify(*self.missing)
        train, test = self.missing
        self.assertIsNone(test["validation"]["cutoffs"]["phase"])
        self.assertIsNone(test["sprsound"]["decisions"]["strict"])
        self.assertTrue(any(f["sprsound_cutoffs"]["strict"] is None
                            for f in train["stress_test"]["outer_folds"]))
        self.reject({"test.icbhi.decisions.strict.metrics.precision": 1,
                     "test.icbhi.decisions.strict.nonempty_zero_false_alarms": True,
                     "test.icbhi.decisions.strict.precision_averages.wheeze": 1,
                     "test.icbhi.decisions.strict.bootstrap.draws_with_both_precisions": 1,
                     "test.icbhi.decisions.strict.bootstrap.percentile_95.precision": [1, 1],
                     "test.icbhi.decisions.strict.goal_vs_transfer.precision_100_percent": True,
                     "test.sprsound.decisions.strict": test["sprsound"]["decisions"]["primary"],
                     "training.stress_test.icbhi.strict.metrics.precision": 0}, pair=self.missing)

    def test_folds(self):
        prefix = "training.stress_test.outer_folds.0."
        self.reject({prefix + "outer_fold": 1, prefix + "cutoffs.phase": None,
                     prefix + "cutoffs.primary": None, prefix + "sprsound_cutoffs.strict": None,
                     prefix + "icbhi.cycles": 1, prefix + "cutoffs.transfer_strict": float("nan"),
                     prefix + "sprsound.decisions.strict.confusion.fp": False,
                     "training.stress_test.icbhi.primary.confusion.tn": 1.5,
                     "training.stress_test.outer_folds": self.pair[0]["stress_test"]["outer_folds"][:-1]})

    def test_patient_uncertainty(self):
        self.assertTrue(_risk_limit(0, 0, None))
        self.assertFalse(_risk_limit(0, 0, 0))
        self.assertTrue(_risk_limit(0, 9, 1 - 0.05 ** (1 / 9)))
        self.assertTrue(_risk_limit(4, 4, 1.0))
        self.assertFalse(_risk_limit(4, 4, True))
        self.assertTrue(_risk_limit(3, 4, 0.95 ** 0.25))
        self.assertFalse(_risk_limit(3, 4, float("nan")))
        row = "test.icbhi.decisions.strict."
        self.reject({row + "any_false_alarm_per_patient_upper_95.all_patients": 0,
                     row + "any_false_alarm_per_patient_upper_95.patients_with_calls": 0,
                     row + "bootstrap.draws": 2001, row + "bootstrap.seed": 41})

    def test_bootstrap_support_and_precision_draws(self):
        row = "test.icbhi.decisions.primary."
        boot = row + "bootstrap."
        self.reject({row + "mean_patient_recall": 0.5,
                     boot + "draws_with_both_precisions": 0,
                     boot + "percentile_95.precision": None,
                     boot + "percentile_95.sensitivity": [1, 0.9],
                     boot + "percentile_95.accuracy": [0.5, float("nan")],
                     boot + "paired_change_95.specificity": [-1.1, 0.1],
                     boot + "paired_change_95.f1": [False, True]})

    def test_primary_threshold_claims(self):
        rank = "test.icbhi.descriptive_ranking_limits."
        self.reject({rank + "any_point_meets_all_three": True,
                     rank + "any_point_meets_all_three_at_99_percent": True,
                     rank + "most_true_positives_at_zero_fp": 1,
                     rank + "max_recall_at_99_percent": 0.9,
                     rank + "highest_precision_with_both_improvements": 1})

    def test_ranking_with_an_improving_threshold(self):
        from examples.verify_confirmation import _ranking_limits

        reference = dict(tp=80, fn=20, tn=890, fp=10)
        for fp in (0, 1, 2):
            with self.subTest(fp=fp):
                counts = dict(tp=99, fn=1, tn=900 - fp, fp=fp)
                zero, high = (99 if fp == 0 else 0), (99 if fp <= 1 else 0)
                limits = dict(
                    most_true_positives_at_zero_fp=zero, max_recall_at_zero_fp=zero / 100,
                    most_true_positives_at_99_percent=high, max_recall_at_99_percent=high / 100,
                    counts_at_highest_precision=counts, highest_precision_with_both_improvements=99 / (99 + fp),
                    any_point_meets_all_three=fp == 0, any_point_meets_all_three_at_99_percent=fp <= 1,
                )
                bound = dict(tp_upper_bound_at_zero_fp=100, tp_upper_bound_at_99_percent=100,
                             precision_upper_bound_with_both_improvements=1)
                primary = dict(confusion=counts, metrics={"precision": 99 / (99 + fp)})
                report = dict(descriptive_ranking_limits=limits, descriptive_evidence_limits=bound,
                              decisions={"primary": primary})
                _ranking_limits(report, reference)
                limits["counts_at_highest_precision"] = dict(counts, fp=fp + 1)
                with self.assertRaises(ValueError):
                    _ranking_limits(report, reference)

    def test_strict_missing_but_high_available(self):
        train, test = deepcopy(self.pair)
        stress, empty = train["stress_test"], self.missing[0]["stress_test"]
        for fold, other in zip(stress["outer_folds"], empty["outer_folds"]):
            fold["cutoffs"]["transfer_strict"] = None
            self.assertGreater(fold["icbhi"]["decisions"]["confirmed"]["calls"], 0)
            fold["icbhi"]["decisions"]["strict"] = other["icbhi"]["decisions"]["strict"]
        with self.assertRaisesRegex(ValueError, "Nested totals"):
            verify(train, test)
        stress["icbhi"]["strict"] = empty["icbhi"]["strict"]
        stress["icbhi_timing"]["strict"] = empty["icbhi_timing"]["strict"]
        verify(train, test)

    def test_nested_timing_denominators_and_coverage(self):
        prefix = "training.stress_test.icbhi_timing.confirmed."
        self.reject({prefix + "with_timing": 1000, prefix + "timing_unavailable": -1,
                     prefix + "center_overlaps": 1000, prefix + "center_fully_covered": 1000,
                     prefix + "overlaps_after_half_cycle_shift": 1000,
                     prefix + "expected_overlaps_uniform_cell": -0.01,
                     "training.stress_test.icbhi_timing.strict.centers_needing_edge_flank": 1000,
                     "test.icbhi.descriptive_evidence_limits.minimum_total_errors_lower_bound": 100000})


class SavedArtifacts(unittest.TestCase):
    def setUp(self):
        import json
        import tempfile
        from pathlib import Path
        from wheeze import confirm, protocol

        self.path = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.train, self.test = _reports()
        self.test["sprsound"]["content_sha256"] = "c" * 64
        for name in ("wheeze", "docs", "examples"):
            (self.path / name).mkdir()
        for name in ("requirements.txt", "docs/confirmation-plan.md", "examples/audit_sources.py",
                     "examples/audit_transfer.py", "examples/freeze_plan.py"):
            (self.path / name).write_text("fixture\n")
        (self.path / "wheeze/fetch_spr.py").write_text('INTER_CONTENT_SHA256 = "' + "c" * 64 + '"\n')
        plan = protocol.render(self.train, self.path)
        (self.path / "confirmation_plan.json").write_bytes(plan)
        (self.path / "confirmation.svg").write_text(confirm.chart(self.test), encoding="utf-8")
        src = self.train["provenance"]["sprsound"]
        receipt = dict(
            protocol_sha256=protocol.sha256(plan), content_sha256="c" * 64, split="inter",
            metadata_sha256=protocol.ACQUISITION_METADATA_SHA256,
            commit=src["commit"], selection_sha256=src["file_lists_sha256"]["inter"],
        )
        for name, data in (("confirmation_stress", self.train), ("confirmation", self.test),
                           ("sprsound_receipt", receipt), ("transfer", {})):
            (self.path / f"{name}.json").write_text(json.dumps(data, allow_nan=False))

    def test_public_verifier_reads_plan_receipt_and_regenerates_svg(self):
        from examples.verify_confirmation import verify_files
        with (patch("examples.verify_confirmation._check_transfer") as comparator,
              patch("examples.verify_confirmation._check_protocol_counts") as sizes):
            self.assertEqual(verify_files(self.path, self.path, root=self.path), self.test)
            comparator.assert_called_once_with(self.test, {})
            sizes.assert_called_once_with(self.test)
            with (self.path / "confirmation.svg").open("a") as stream:
                stream.write("altered")
            with self.assertRaisesRegex(ValueError, "Figure"):
                verify_files(self.path, self.path, root=self.path)

    def test_replay_checks_both_prediction_fingerprints_even_when_counts_match(self):
        import json
        import shutil
        from examples.verify_confirmation import verify_files

        replay = self.path / "replay"
        replay.mkdir()
        for filename in ("confirmation.json", "confirmation_stress.json", "confirmation.svg"):
            shutil.copyfile(self.path / filename, replay / filename)
        with (patch("examples.verify_confirmation._check_transfer"),
              patch("examples.verify_confirmation._check_protocol_counts")):
            verify_files(replay, self.path, root=self.path)
            for source in ("icbhi", "sprsound"):
                changed = deepcopy(self.test)
                changed[source]["predictions_sha256"] = "0" * 64
                (replay / "confirmation.json").write_text(json.dumps(changed))
                with self.assertRaisesRegex(ValueError, f"{source} scores or decisions"):
                    verify_files(replay, self.path, root=self.path)

    def test_protocol_coverage_includes_empty_recordings_and_synthetic_controls(self):
        from examples.verify_confirmation import _check_protocol_counts
        from wheeze import interference
        import numpy as np

        def score(waves, stems, times):
            return {key: np.zeros(len(waves), bool)
                    for key in ("transfer", "primary", "confirmed", "strict")}

        report = deepcopy(self.test)
        report["sprsound_train"]["recordings"] = 1949
        test = report["sprsound"]["test"]
        test["recordings"] = 355
        probe = report["synthetic_interference"] = interference.evaluate(score)
        _check_protocol_counts(report)
        for data, field, value in ((test, "recordings", 354), (test, "patients_with_events", 42),
                                   (probe, "seed", 1), (probe, "conditions", probe["conditions"][:-1]),
                                   (probe["conditions"][2]["paired"]["calls"], "strict", 1)):
            with patch.dict(data, {field: value}), self.assertRaises(ValueError):
                _check_protocol_counts(report)

    def test_exact_transfer_replay_needs_more_than_counts(self):
        from examples.verify_confirmation import _check_transfer, _TRANSFER
        test = deepcopy(self.test)
        ic = test["icbhi"]
        ic["previous"]["confusion"] = dict(_TRANSFER)
        val = test["validation"]
        cuts = {old: {"threshold": val["cutoffs"][name]} for old, name in
                (("primary", "transfer_primary"), ("strict", "transfer_strict"),
                 ("high_precision", "transfer_high"))}
        ref = dict(validation=dict(selection_sha256=val["transfer_selection_sha256"], cutoffs=cuts),
                   score_summary={"transfer": dict(ic["previous_ranking"])},
                   test=ic["test"], split=test["split"],
                   primary=ic["previous"], strict=ic["transfer_strict_gate"])
        _check_transfer(test, ref)
        ref["score_summary"]["transfer"]["sha256_float64_le"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            _check_transfer(test, ref)
        cuts["strict"]["threshold"] = 0
        with self.assertRaisesRegex(ValueError, "cutoff"):
            _check_transfer(test, ref)
