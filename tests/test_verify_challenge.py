"""Reject misleading edits to the published aggregates without a model or any recordings."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from examples.verify_challenge import verify_files

REPORTS = Path(__file__).resolve().parents[1] / "reports"


class FollowupReports(unittest.TestCase):
    def setUp(self):
        self.document = json.loads((REPORTS / "challenge_training.json").read_bytes())
        self.first, self.second = self.document["nested"]["partitions"]
        self.folder = Path(self.enterContext(TemporaryDirectory()))

    def save(self):
        (self.folder / "challenge_training.json").write_text(json.dumps(self.document))

    def reject(self, message):
        self.save()
        with self.assertRaisesRegex(ValueError, message):
            verify_files(self.folder, REPORTS, training_only=True)

    def test_saved_outcomes_include_only_eligible_rules(self):
        self.assertEqual(verify_files(REPORTS, REPORTS), self.document["nested"]["eligible"])

    def test_relabelled_copy_is_not_another_partition(self):
        self.second.update(deepcopy(self.first), seed=self.second["seed"], sensitivity={})
        self.reject("repeated nested fingerprint")

    def test_source_fingerprints_must_match(self):
        self.document["sources_sha256"]["followup/nested.py"] = "a" * 64
        self.reject("followup/nested.py")

    def test_cohort_metadata_must_match(self):
        self.document["training"].pop("hf_lung")
        self.reject("input or split")

    def test_stricter_diagnostic_is_distinct_from_advancement(self):
        r = self.first["detection_checks"]
        r["stricter_check"] = not r["stricter_check"]
        self.reject("stricter detection")

    def test_each_assignment_counts_once(self):
        self.document["screen"]["detection"]["peers"]["matched_call_tp_gain"].append(10)
        self.reject("detection comparisons")

    def test_rule_cannot_change_microphone_pairing(self):
        groups = self.first["metrics"]["precision"]["by_alignment"]
        a, b = groups["aligned"], groups["unpaired"]
        source, dest = (a, b) if a["tn"] else (b, a)
        source["tn"] -= 1
        dest["tn"] += 1
        self.reject("microphone counts")

    def test_removing_the_best_contributor_must_reduce_a_positive_gain(self):
        checks = self.document["screen"]["detection"]["crossdomain"]
        i = max(range(5), key=checks["tp_gain"].__getitem__)
        self.assertGreater(checks["tp_gain"][i], 0)
        checks["tp_gain_without_best_patient"][i] = checks["tp_gain"][i]
        self.reject("most helpful patient")

    def test_agreement_cannot_retract_a_timed_call(self):
        # Keep the class totals and all five-fold sums intact. Move one timed
        # false alarm into a fold where agreement made the same number.
        folds = self.first["folds"]
        target = next(f for f in folds if f["settings"]["detection"] is not None
                      and f["outcomes"]["timed"]["fp"] == f["outcomes"]["detection"]["fp"]
                      and f["outcomes"]["timed"]["tn"])
        source = next(f for f in folds if f is not target
                      and f["outcomes"]["timed"]["fp"] > f["coverage"]["timed"]["patients_with_false_calls"])
        for f, delta in ((target, 1), (source, -1)):
            f["outcomes"]["timed"]["fp"] += delta
            f["outcomes"]["timed"]["tn"] -= delta
        self.reject("Inconsistent nested calls")

    def test_a_lower_timed_control_cutoff_cannot_reduce_detections(self):
        fold = next(f for f in self.first["folds"]
                    if f["outcomes"]["timed"]["tp"] > f["outcomes"]["timed_control"]["tp"])
        settings = fold["settings"]
        settings["base"]["primary"] = 20.0
        settings["timed_control"] = ({"threshold": 0.0} if settings["precision_family"] == "robust"
                                     else {"primary": 0.0, "purity": None})
        self.reject("Inconsistent nested calls")

    def test_pooled_metrics_cannot_change_coverage(self):
        self.first["folds"][0]["coverage"]["precision"]["patients_hit"] += 77
        self.reject("patient coverage")

    def test_agreement_setting_must_be_available_in_the_search(self):
        settings = self.first["folds"][0]["settings"]
        settings["detection"] = {"allowance": 0.25, "support": "never"}
        self.reject("Invalid agreement setting")

    def test_control_must_use_the_same_calibration_family(self):
        settings = self.second["folds"][2]["settings"]
        if settings["precision_family"] == "robust":
            settings["transfer_control"] = {"threshold": 2.555}
            self.reject("Invalid margin cutoff")
        else:
            settings["transfer_control"] = {"primary": 2.5, "purity": 0.65}
            self.reject("Invalid gliding tone cutoff")

    def test_assignment_hashes_must_be_distinct(self):
        stamps = self.document["screen"]["decision_sha256"]
        stamps["device"] = stamps["tone"]
        self.reject("screen fingerprint")

    def test_only_screen_survivors_can_be_ranked_under_stress(self):
        self.document["screen"]["stress"]["hf"]["coincidence"] = {}
        self.reject("Unexpected stress scoring")

    def test_invalid_uncertainty_claim_is_rejected(self):
        self.second["metrics"]["precision"]["bootstrap"]["draws"] = 200_000
        self.reject("bootstrap support")

    def test_no_silent_omission_of_a_probe(self):
        self.first["sensitivity"].pop("pink_20db")
        self.reject("sensitivity analyses")

    def test_evaluation_must_match_the_training_decision(self):
        name = "challenge_training.json"
        (self.folder / name).write_bytes((REPORTS / name).read_bytes())
        path = self.folder / "challenge.json"
        if any(self.document["nested"]["eligible"].values()):
            data = json.loads((REPORTS / path.name).read_bytes())
            data["decisions"].pop(next(iter(data["decisions"])))
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "unauthorized decision"):
                verify_files(self.folder, REPORTS)
        else:
            path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "No method qualified"):
                verify_files(self.folder, REPORTS)
