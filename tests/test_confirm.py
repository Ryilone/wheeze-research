"""Protect the two test cohorts and whole-patient inner evaluations."""

import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from tests.test_data import SPLIT, STEMS, archive
from tests.test_time_validation import _cohort
from tests.test_validation import examples
from wheeze import confirm, confirm_stress, confirmation, phase
from wheeze.data import ROOT


def selection(threshold=0):
    return {
        "selection_sha256": "verified",
        "cutoffs": dict(primary=threshold, phase=0.6, transfer_primary=1,
                        transfer_high=2, transfer_strict=3),
        "sprsound_cutoffs": dict(primary=0.5, strict=threshold),
    }


class AccessTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        self.z = self.enterContext(archive(STEMS))
        self.read = self.enterContext(patch.object(self.z, "read", wraps=self.z.read))
        self.enterContext(patch.object(
            confirm.events, "read_training", return_value={STEMS[2]: []}
        ))
        self.enterContext(patch.object(confirm.auxiliary, "read_steth"))
        hf = _cohort(2).targets
        self.enterContext(patch.object(confirm.timing, "stethoscope", return_value=(hf, hf)))
        self.enterContext(patch.object(confirm.joint, "prepare",
                                       return_value=SimpleNamespace(labels=hf.labels, summary={})))
        fit = SimpleNamespace(
            split="train", y=hf.labels, rec=np.arange(4), recordings=4,
            held=np.array([True, True, False, False]), patients=np.repeat([2, 5], 2),
            signals=[np.zeros(4000)] * 4,
        )
        self.read_spr = self.enterContext(patch.object(confirm.spr, "read_events", return_value=fit))
        self.validate = self.enterContext(patch.object(
            confirm.Study, "validate", return_value=(selection(), None, None, None, None)
        ))
        self.verify = self.enterContext(patch.object(confirm.fetch_spr, "verify_cohort"))
        self.refit = self.enterContext(patch.object(confirm.Study, "refit", return_value=(1, 2)))

    def run_experiment(self, **kwargs):
        return confirm.run(self.z, SPLIT, Path("synthetic"), device="cpu", **kwargs)

    def assert_training_only(self):
        names = [args.args[0] for args in self.read.call_args_list]
        self.assertEqual(names, [ROOT + STEMS[2] + ext for ext in [".wav", ".txt"]])
        self.read_spr.assert_called_once_with(Path("synthetic/sprsound"), "train")
        self.refit.assert_not_called()

    def test_bad_digest_stops_before_test_recordings_or_annotations(self):
        with self.assertRaisesRegex(ValueError, "Neither test cohort"):
            self.run_experiment(expected_selection="wrong")
        self.assert_training_only()
        self.verify.assert_not_called()

    def test_bad_inter_cache_aborts_before_icbhi_test_or_final_fit(self):
        self.verify.side_effect = ValueError("Missing pinned SPRSound inter content SHA-256")
        with self.assertRaisesRegex(ValueError, "Missing pinned"):
            self.run_experiment(expected_selection="verified")
        self.assert_training_only()
        self.verify.assert_called_once_with(Path("synthetic/sprsound"), "inter")

    def test_validation_and_nested_check_are_training_only(self):
        with patch.object(confirm_stress, "nested", return_value={"folds": []}):
            result = self.run_experiment(stress=True)
        self.assertIn("stress_test", result)
        self.assert_training_only()
        self.read.reset_mock()
        self.read_spr.reset_mock()
        result = self.run_experiment(validation_only=True)
        self.assertNotIn("icbhi", result)
        self.assertNotIn("sprsound", result)
        self.assert_training_only()

    def test_both_sources_checked_before_scoring(self):
        with patch.object(confirm, "_icbhi") as ic, patch.object(confirm, "_sprsound") as spr:
            # The spy returns SPRSound training patients for the inter request.
            with self.assertRaisesRegex(ValueError, "patient appears"):
                self.run_experiment(expected_selection="verified")
        ic.assert_not_called()
        self.assertEqual([x.args[1] for x in self.read_spr.call_args_list], ["train", "inter"])
        spr.assert_not_called()


class NestedTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        inputs, data = examples()
        ic, external = _cohort(10), _cohort(10)
        ic.patients = data.patients
        support = phase.Confirmation(np.zeros(20), np.zeros(20), np.zeros((20, 48)))
        self.study = confirm.Study(data, inputs, np.zeros(20), None, ic, None, external,
                                   support, (support, support), external.patients % 2 == 0)
        self.folds = ic.folds(5)
        self.event_folds = external.folds(5)
        frames = np.zeros((20, 4, 48))
        frames[:, 0, 2:5] = 3
        frames[:, 3, 0] = np.arange(20)
        support.by_cell[:, 3] = 0.8
        self.raw = confirmation.Predictions({}, frames)

    def test_unavailable_folds_count_as_misses_and_both_cohorts_are_isolated(self):
        visits = []

        def validate(inner, device):
            index = len(visits)
            visits.append((inner.icbhi.patients, inner.sprsound.patients))
            data = selection()
            if len(visits) == 1:
                data["cutoffs"]["transfer_strict"] = None
                data["sprsound_cutoffs"]["strict"] = None
            np.testing.assert_array_equal(
                inner.reference_rows, self.study.reference_rows[self.event_folds != index]
            )

            def score(predictions, quiet, images, support, periodic, stems, bounds):
                rows = np.flatnonzero(self.folds == index)
                np.testing.assert_array_equal(predictions.frames[:, 3, 0], rows)
                np.testing.assert_array_equal(periodic, rows)
                np.testing.assert_array_equal(images.pixels[:, 0], rows)
                return confirmation.Scores(*(np.ones(len(rows)) * 4 for _ in range(6)))

            return data, None, None, None, SimpleNamespace(score=score)

        with patch.object(confirm.Study, "validate", validate):
            r = confirm_stress.nested(self.study, "cpu", self.folds, self.raw, np.ones(20))
        self.assertEqual(len(visits), 5)
        for i, (first, second) in enumerate(visits):
            np.testing.assert_array_equal(first, self.study.icbhi.patients[self.folds != i])
            np.testing.assert_array_equal(second, self.study.sprsound.patients[self.event_folds != i])
        for cohort in ("icbhi", "sprsound"):
            self.assertEqual(r[cohort]["strict"]["confusion"], {"tp": 8, "fp": 8, "tn": 2, "fn": 2})
            self.assertEqual(r[cohort]["primary"]["calls"], 20)
        json.dumps(r, allow_nan=False)

    def test_timing_checks_use_real_cells_and_the_strongest_eligible_center(self):
        targets = self.study.icbhi.targets
        # Five real cells 1..5. Cell 3 is the center. A two-cell rotation
        # moves the annotation at cell 1 to cell 3. Ignore all padding.
        targets.images.edges[:] = np.clip(np.arange(49) - 1, 0, 5)
        targets.dense[:4, 0, 1:6] = 0
        targets.dense[0, 0, 3] = 1
        targets.dense[1, 0, 3] = 0.25
        targets.dense[2, 0, 1] = 1
        targets.dense[3, 0, 3] = 1  # A false positive cannot count as a match.
        self.study.support.by_cell[:, 6] = 1  # Higher, but padded.
        y = np.arange(20) != 3
        calls = {"confirmed": np.arange(20) < 5, "strict": np.arange(20) < 2}
        result = confirm_stress.timing_check(
            y, calls, self.raw.frames, self.study.support.by_cell, targets,
        )
        self.assertAlmostEqual(result["confirmed"].pop("expected_overlaps_uniform_cell"), 3 / 5)
        self.assertEqual(result["confirmed"], {
            "with_timing": 3, "timing_unavailable": 1, "center_overlaps": 2,
            "center_fully_covered": 1, "overlaps_after_half_cycle_shift": 1,
        })
        self.assertEqual(result["strict"]["with_timing"], 2)
        self.assertEqual(result["strict"]["overlaps_after_half_cycle_shift"], 0)
        self.assertEqual(result["strict"]["centers_needing_edge_flank"], 2)
        self.assertAlmostEqual(result["strict"]["expected_overlaps_uniform_cell"], 2 / 5)
        with self.assertRaisesRegex(ValueError, "no supporting center"):
            confirm_stress.timing_check(
                y, calls, self.raw.frames, np.zeros_like(self.study.support.by_cell), targets,
            )

    def test_timing_check_chooses_earliest_tie_and_respects_bounds(self):
        targets = self.study.icbhi.targets
        targets.dense[0, 0] = 0
        targets.dense[0, 0, 1] = 1
        # The first run is equally strong, but has no preceding low cell.
        self.raw.frames[0, 0] = 0
        self.raw.frames[0, 0, :3] = 3
        self.raw.frames[0, 0, 4:7] = 3
        self.study.support.by_cell[0, [1, 5]] = 0.9
        mask = np.arange(20) == 0
        result = confirm_stress.timing_check(
            mask, {"confirmed": mask, "strict": mask}, self.raw.frames,
            self.study.support.by_cell, targets,
        )
        self.assertEqual(result["confirmed"]["center_overlaps"], 1)
        self.assertEqual(result["strict"]["center_overlaps"], 0)
        self.assertEqual(result["strict"]["centers_needing_edge_flank"], 0)
        targets.dense[0, 0, 1 + 24] = 1
        result = confirm_stress.timing_check(
            mask, {"confirmed": mask, "strict": mask}, self.raw.frames,
            self.study.support.by_cell, targets,
        )
        self.assertEqual(result["confirmed"]["overlaps_after_half_cycle_shift"], 1)
        self.assertEqual(result["strict"]["overlaps_after_half_cycle_shift"], 0)

    def test_overlapping_patient_is_an_error(self):
        self.folds[0] = (self.folds[1] + 1) % 5
        with patch.object(confirm.Study, "validate", Mock(return_value=(selection(),))):
            with self.assertRaisesRegex(ValueError, "overlap"):
                confirm_stress.nested(self.study, "cpu", self.folds, self.raw, np.ones(20))
