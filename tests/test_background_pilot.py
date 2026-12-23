"""Exercise the probe on artificial signals and check the published counts."""

import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from examples import background_pilot as pilot
from wheeze.data import CycleSet, RATE


def example():
    rng = np.random.default_rng(101)
    people = np.repeat(np.arange(20), 2)
    y = ((people < 12) & (np.arange(len(people)) % 2 == 1)).astype(int)
    t = np.arange(RATE // 2) / RATE
    waves = [rng.standard_normal(len(t)) + z * 2 * np.sin(2 * np.pi * rng.uniform(250, 440) * t)
             for z in y]
    return CycleSet(waves, people.astype(str), np.tile([[0, 0.5], [0.5, 1]], (20, 1)),
                    people, np.full(len(y), "A"), y, np.zeros_like(y))


class BackgroundPilot(unittest.TestCase):
    def test_reference_report_counts_every_cycle_and_original_detection(self):
        path = Path(__file__).resolve().parents[1] / "reports" / "background_pilot.json"
        report = json.loads(path.read_bytes())
        self.assertEqual(len(report["folds"]), 5)
        for key, total in (("patients", 77), ("recordings", 526), ("cycles", 4025)):
            self.assertEqual(report["training"][key], total)
            self.assertEqual(sum(f[key] for f in report["folds"]), total)
        for fold in report["folds"]:
            self.assertEqual(fold["mixed_recordings"], fold["recordings"])
            self.assertEqual(fold["mixed_cycles"], fold["cycles"])
        self.assertEqual(sum(f["reflected_recordings"] for f in report["folds"]), 137)
        for rule in ("primary", "strict"):
            clean = report[rule]["clean"]
            for key in pilot.NAMES:
                row = report[rule][key]
                tp, fp, tn, fn = (row[k] for k in ("tp", "fp", "tn", "fn"))
                self.assertEqual((tp + fn, tn + fp), (786, 3239))
                for outcome in ("tp", "fp"):
                    kept = clean[outcome] - row["lost_" + outcome]
                    self.assertEqual(kept + row["added_" + outcome], row[outcome])
                self.assertAlmostEqual(row["precision"], tp / (tp + fp))
                self.assertAlmostEqual(row["sensitivity"], tp / 786)
                self.assertAlmostEqual(row["accuracy"], (tp + tn) / 4025)
        clean, real, noise = (report["primary"][k] for k in pilot.NAMES)
        kept = real["tp"] - real["added_tp"]
        self.assertEqual((kept, clean["tp"], real["fp"] - clean["fp"],
                          real["fp"] - noise["fp"]), (496, 573, -23, 30))
        self.assertLess(kept / clean["tp"], .90)
        self.assertEqual(report["mechanism"], {
            "fraction_of_clean_hits_retained": kept / clean["tp"],
            "more_false_calls_than_both_controls": False,
            "supports_retraining": False,
        })

    def test_all_donors_are_fitting_patients_and_each_person_is_held_once(self):
        x = example()
        held = []

        def mix(target, donors, *, seed, actual=pilot.mix):
            self.assertFalse(np.intersect1d(target.patients, donors.patients).size)
            self.assertEqual(len(target.y) + len(donors.y), len(x.y))
            held.extend(np.unique(target.patients))
            return actual(target, donors, seed=seed)

        with patch.object(pilot, "mix", mix):
            result = pilot.predict(x)
        self.assertEqual(sorted(held), list(range(20)))
        folds, scores, cuts, details = result
        self.assertEqual(sum(f["mixed_cycles"] for f in details), len(x.y))
        self.assertEqual(np.unique(folds).size, 5)
        self.assertTrue(np.isfinite(cuts[:, 0]).all())
        self.assertFalse(np.array_equal(scores["real"], scores["placebo"]))
        report = pilot.summarize(x, *result)
        for rule in ("primary", "strict"):
            for key in pilot.NAMES:
                r = report[rule][key]
                self.assertEqual((r["tp"] + r["fn"], r["fp"] + r["tn"]), (12, 28))

    def test_retention_only_counts_original_true_calls(self):
        x = example()
        clean = x.y == 1
        clean[1] = False
        changed = x.y == 1
        changed[3] = False
        changed[0] = True
        c = pilot.performance(x, changed, clean)
        self.assertEqual((c["added_tp"], c["lost_tp"], c["added_fp"]), (1, 1, 1))
        self.assertEqual(c["tp"], clean.sum())

    def test_no_clean_hits_have_no_retention_interval(self):
        x = example()
        calls = dict.fromkeys(pilot.NAMES, np.zeros(len(x.y), bool))
        values = pilot.paired(x.y, x.patients, calls)
        self.assertEqual(values["real_retention"], {"draws": 0, "percentile_95": None})
        self.assertEqual(values["net_fp_real_minus_placebo"]["percentile_95"], [0, 0])

    def test_reader_loads_training_only(self):
        with (patch("examples.background_pilot.ZipFile") as archive,
              patch.object(type(pilot.SPLIT), "verify"),
              patch.object(Path, "read_text", return_value="training assignments"),
              patch.object(pilot.data, "partition", return_value=(["fit"], ["test"])),
              patch.object(pilot.data, "split_audit", return_value={"final_shared_patients": 0}),
              patch.object(pilot.data, "read_cycles") as read):
            pilot.read_training(Path("."))
            read.assert_called_once_with(archive.return_value.__enter__.return_value, ["fit"])
