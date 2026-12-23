"""Exercise the CLI with fabricated cohorts and patient-disjoint spy models."""


import hashlib
import json
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch

from wheeze import cli, confirm, confirm_validation, data, detector, event_images
from wheeze import fetch, goal, joint, phase, protocol, temporal, timing


CELLS = event_images.CELLS
IC, SPR, HF = 1, 2, 3
TRAIN_IC = set(range(1, 11))
TRAIN_SPR = set(range(1, 13))   # IDs deliberately overlap across sources.


def tokens(source, patients, bit):
    rows = np.zeros((len(patients), CELLS), dtype=np.int32)
    rows[:, :3] = np.column_stack((np.full(len(rows), source), patients, bit))
    return rows


def images(rows, names=None):
    return event_images.Images(np.asarray(rows)[:, :3].copy(),
                               np.tile(np.arange(CELLS + 1), (len(rows), 1)))


def features(rows):
    x = np.zeros((len(rows), 54))
    x[:, :3] = np.asarray(rows)[:, :3]
    x[:, [13, 31, 49]] = x[:, 1:2]   # Distinct grouping values in tone_folds.
    return detector.Inputs(x, {})


def support(rows, stems, bounds, *, control=False, edges=None):
    n = len(rows)
    local = np.zeros((n, CELLS)) if edges is not None else None
    if local is not None:
        local[:, 4] = 0.8
    return phase.Confirmation(np.full(n, 0.2 if control else 0.8), np.zeros(n), local)


def as_json(text):
    def invalid(value):
        raise AssertionError(f"Non-standard JSON token {value}")
    return json.loads(text, parse_constant=invalid)


class SyntheticCLI(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.output = self.root / "new"
        self.reads = []
        self.fits = []
        self.rotate_ic = self.rotate_spr = self.no_event_cut = False
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        # One training person uses both devices. A second person appears in
        # the supplied split on both sides and must move entirely to evaluation.
        train = [f"{i}_1_L_sc_{'A' if i <= 5 else 'B'}" for i in sorted(TRAIN_IC)]
        train.append("1_2_L_sc_B")
        held = ["101_1_L_sc_A", "101_2_L_sc_B", "102_1_L_sc_A", "103_1_L_sc_B"]
        self.train, self.held = sorted(train), sorted(held)
        split = self.root / "dummy.txt"
        split.write_text("".join(f"{stem} train\n" for stem in train + held[:1])
                         + "".join(f"{stem} test\n" for stem in held[1:]))
        archive = self.root / "dummy.zip"
        with ZipFile(archive, "w") as z:
            for stem in train + held:
                # Inert filenames for the ZIP directory audit. No media supplied.
                for suffix in (".wav", ".txt"):
                    z.writestr(data.ROOT + stem + suffix, f"token-{stem}")
        for attr, path in (("SPLIT", split), ("ARCHIVE", archive)):
            src = fetch.Source(path.name, "", hashlib.sha256(path.read_bytes()).hexdigest())
            for mod in (cli, confirm):
                self.enterContext(patch.object(mod, attr, src))

        hf = tokens(HF, np.array([80, 80]), np.array([0, 1]))
        labels = np.array([0, 1])
        targets = timing.Targets(images(hf), labels, np.full((2, 4, CELLS), -1, np.float32))
        self.hf_extra = joint.Supplement(torch.zeros(2), labels, {"training_windows": 2})
        for module, name, replacement in (
            (confirm, "read_cycles", self.read_ic),
            (confirm.spr, "read_events", self.read_spr),
            (confirm.interference, "cases", self.synthetic_controls),
            (confirm.fetch_spr, "verify_cohort", self.check_inter),
            (confirm.events, "read_training", lambda *_: {s: () for s in self.train}),
            (confirm.auxiliary, "read_steth", lambda _: object()),
            (joint, "prepare", lambda _: self.hf_extra),
            (timing, "stethoscope", lambda _: (targets, None)),
            (detector, "transform", features),
            (event_images, "transform", images),
            (phase, "measure", support),
            (confirm.evidence, "quiet_rates", lambda rows, _: np.zeros(len(rows))),
            (joint, "fit", self.transfer_fit),
            (temporal, "fit", self.timed_fit),
            (temporal, "fit_external", self.reference_fit),
            (temporal, "predict", self.timed_predict),
        ):
            self.enterContext(patch.object(module, name, replacement))

    def synthetic_controls(self):
        # The model spies accept numeric tokens in place of actual waveforms.
        waves = list(tokens(IC, np.full(3, 901), np.array([0, 1, 0])))
        stems = np.array(["901_1_L_mc_S", "901_1_R_mc_S", "901_1_L_sc_S"])
        yield "clean", None, waves, stems, np.tile([0, 3], (3, 1))

    def check_inter(self, directory, split):
        self.assertEqual(split, "inter")
        self.assertEqual(self.reads, ["train-ic", "train-spr"])

    def read_ic(self, archive, stems):
        train = stems == self.train
        self.assertEqual(stems, self.train if train else self.held)
        self.reads.append("train-ic" if train else "held-ic")
        if train:
            n = len(stems) * 24
            y = np.arange(n) % 2
        else:
            self.assertEqual(self.fits[-1], (TRAIN_IC, TRAIN_SPR))
            # goal.check requires the same two class totals as the built-in
            # reference. This synthetic ordering has no real observations.
            n = sum(goal.REFERENCE.values())
            positive = goal.REFERENCE["tp"] + goal.REFERENCE["fn"]
            y = np.zeros(n, int)
            y[1:2 * positive:2] = 1
            if self.rotate_ic:
                y = np.roll(y, 1)
        names = np.asarray(stems)[np.arange(n) * len(stems) // n]
        patients = np.array([data.patient(s) for s in names])
        cells = np.arange(n)
        return data.CycleSet(
            list(tokens(IC, patients, cells % 2)), names,
            np.column_stack((cells, cells + 1)) / 100, patients,
            np.array([s.rsplit("_", 1)[-1] for s in names]), y, np.zeros_like(y),
        )

    def read_spr(self, path, split):
        self.assertEqual(path, self.root / "sprsound")
        self.assertIn(split, ("train", "inter"))
        train = split == "train"
        self.reads.append("train-spr" if train else "held-spr")
        ids = np.repeat(sorted(TRAIN_SPR) if train else [105, 106, 107], 4)
        bit = np.arange(len(ids)) % 2
        y = bit.astype(np.int8)
        if train and self.no_event_cut:
            bit[0] = 1  # One negative tied with the best positive.
        if not train and self.rotate_spr:
            y = 1 - y
        return SimpleNamespace(
            split=split, content_sha256="synthetic", recordings=len(set(ids)), rec=ids, patients=ids,
            held=(ids > 9) if train else None, y=y, kind=np.where(y, "Wheeze", "Normal"),
            signals=list(tokens(SPR, ids, bit)),
        )

    def transfer_fit(self, inputs, y, supplement, device):
        self.assertIs(supplement, self.hf_extra)
        self.assertEqual(device, "cpu")
        x = inputs.periodic
        self.assertTrue(np.all(x[:, 0] == IC))
        np.testing.assert_array_equal(x[:, 2], y)
        trained = set(x[:, 1])
        self.assertTrue(trained <= TRAIN_IC)

        def components(rows):
            data = rows.periodic
            self.assertFalse(trained & set(data[:, 1]))
            self.assertTrue(np.all(data[:, 0] == IC))
            value = np.where(data[:, 2], 6.0, -5.0)
            return {key: value for key in ["periodicity", "joint", *detector.VIEWS]}
        return SimpleNamespace(components=components)

    def timed_fit(self, ic, hf, spr, *, seed=230):
        groups = {}
        for source, rows, expected in ((IC, ic, TRAIN_IC), (HF, hf, {80}), (SPR, spr, TRAIN_SPR)):
            self.assertEqual(rows.pixels.device.type, "cpu")
            x = rows.pixels.numpy()
            self.assertTrue(np.all(x[:, 0] == source))
            groups[source] = set(x[:, 1])
            self.assertTrue(groups[source] <= expected)
            self.assertEqual(tuple(rows.tags.shape), (len(x), 5, CELLS))
        self.fits.append((groups[IC], groups[SPR]))
        return groups

    def reference_fit(self, hf, spr):
        a, b = hf.pixels.numpy(), spr.pixels.numpy()
        self.assertTrue(np.all(a[:, 0] == HF))
        self.assertTrue(np.all(b[:, 0] == SPR))
        self.assertTrue(set(b[:, 1]) <= set(range(1, 10)))
        return {IC: set()}  # Fail if the reference is ever used to predict SPRSound.

    def timed_predict(self, model, pixels):
        source, = np.unique(pixels[:, 0])
        self.assertIn(source, (IC, SPR))
        self.assertFalse(model[source] & set(pixels[:, 1]))
        a = np.zeros((len(pixels), 4, CELLS), np.float32)
        a[:, 0] = -3
        a[pixels[:, 2] == 1, 0, 3:6] = 8
        return a

    def invoke(self, *flags):
        self.reads.clear()
        self.fits.clear()
        argv = ["wheeze.confirm", "--device", "cpu", "--data-dir", str(self.root),
                "--output-dir", str(self.output), *flags]
        stdout, stderr = StringIO(), StringIO()
        with patch.object(sys, "argv", argv), redirect_stdout(stdout), redirect_stderr(stderr):
            confirm.main()
        self.assertIn("Training selection SHA-256", stderr.getvalue())
        return stdout.getvalue()

    def full(self, *flags):
        stdout = self.invoke(*flags)
        self.assertEqual(self.reads, ["train-ic", "train-spr", "held-ic", "held-spr"])
        self.assertIn("confirmation.svg", stdout)
        report = as_json((self.output / "confirmation.json").read_text())
        chart = ET.parse(self.output / "confirmation.svg").getroot()
        self.assertEqual(chart.get("role"), "img")
        desc = chart.find("{http://www.w3.org/2000/svg}desc").text
        ic = report["icbhi"]
        self.assertEqual(ic["precision_target"]["deciding_rule"], "strict")
        self.assertEqual(ic["goal"]["deciding_rule"], "primary")
        self.assertEqual(ic["goal"]["all_three"], ic["decisions"]["primary"]["goal_vs_transfer"]["all_three"])
        self.assertLessEqual(ic["decisions"]["strict"]["calls"], ic["transfer_strict_gate"]["calls"])
        self.assertEqual(report["provenance"]["device"], "cpu")
        self.assertFalse(ic["previous_reproduced"])
        self.assertEqual(ic["frozen_transfer_reference"], confirm.TRANSFER_PRIMARY)
        self.assertEqual(ic["decisions"]["primary"]["goal_vs_transfer_rerun"]["higher_recall"], False)
        self.assertEqual(report["split"]["recordings_moved_to_test"], 1)
        self.assertEqual(report["split"]["final_shared_patients"], 0)
        controls, = report["synthetic_interference"]["conditions"]
        self.assertEqual(controls["paired"]["inputs"], 2)
        self.assertEqual(controls["single"]["inputs"], 1)
        self.assertEqual(set(controls["single"]["calls"]), {"transfer", "primary", "confirmed", "strict"})
        for name, label in (("primary", "Timed model, primary"), ("confirmed", "Confirmed"),
                            ("strict", "Strict")):
            row = ic["decisions"][name]
            c = row["confusion"]
            self.assertEqual(sum(c.values()), ic["test"]["cycles"])
            self.assertEqual(row["calls"], c["tp"] + c["fp"])
            self.assertIn(f"{label}. {row['calls']} calls. True positives {c['tp']}. "
                          f"False positives {c['fp']}. Missed wheezes {c['fn']}.", desc)
            for key in c:
                self.assertEqual(sum(v["confusion"][key] for v in row["by_device"].values()), c[key])
                self.assertEqual(sum(v["confusion"][key] for v in row["by_crackle"].values()), c[key])
                self.assertEqual(sum(v["confusion"]["calls"][key] for v in
                                     ic["microphones"][name].values()), c[key])
        for row in report["sprsound"]["decisions"].values():
            if row is not None:
                self.assertEqual(sum(row["confusion"].values()), 12)
                self.assertEqual(sum(v["calls"] for v in row["by_event_type"].values()), row["calls"])
        return report

    def test_held_crackle_labels_only_affect_the_error_breakdown(self):
        def alternate(archive, stems):
            cycles = self.read_ic(archive, stems)
            if stems == self.held:
                cycles.crackles[::3] = 1
            return cycles

        before = self.full()
        with patch.object(confirm, "read_cycles", alternate):
            after = self.full()
        for key in ("primary", "confirmed", "strict"):
            a = before["icbhi"]["decisions"][key].pop("by_crackle")
            b = after["icbhi"]["decisions"][key].pop("by_crackle")
            self.assertEqual(set(a), {"absent"})
            self.assertEqual(set(b), {"absent", "present"})
        self.assertEqual(before, after)

    def test_validation_replay_and_counterfactual_labels(self):
        training = as_json(self.invoke("--validation-only"))
        self.assertEqual(self.reads, ["train-ic", "train-spr"])
        self.assertFalse(self.output.exists())
        validation = dict(training["validation"])
        digest = validation.pop("selection_sha256")
        self.assertEqual(digest, confirm_validation.fingerprint(validation))
        self.assertEqual(set(validation["icbhi"]), {"grouped", "device", "tone",
                                                   "shuffled_42", "shuffled_617"})
        args = ("--expect-selection", digest)
        first = self.full(*args)
        self.assertEqual(first["validation"], training["validation"])
        self.assertEqual(first, self.full(*args))
        self.rotate_spr = True
        second = self.full(*args)
        self.assertEqual(first["icbhi"], second["icbhi"])
        self.assertNotEqual(first["sprsound"]["decisions"], second["sprsound"]["decisions"])
        self.rotate_ic = True
        third = self.full(*args)
        self.assertEqual(second["sprsound"], third["sprsound"])
        for key in ("icbhi", "sprsound"):
            self.assertEqual(first["validation"], third["validation"])
            a, b = first[key], third[key]
            self.assertEqual(a["ranking"]["sha256_float64_le"], b["ranking"]["sha256_float64_le"])
            self.assertEqual(a["predictions_sha256"], b["predictions_sha256"])
            for rule, row in a["decisions"].items():
                self.assertEqual(row["calls"], b["decisions"][rule]["calls"])
                self.assertGreater(row["calls"], 0)
                self.assertNotEqual(row["confusion"], b["decisions"][rule]["confusion"])

    def test_plan_digest_covers_more_than_the_selection(self):
        training = as_json(self.invoke("--validation-only"))
        expected = protocol.sha256(protocol.render(training))
        args = ("--expect-plan", expected)
        self.full(*args)
        different = {**training["provenance"], "device": "other"}
        with patch.object(confirm, "_provenance", return_value=different), \
                self.assertRaisesRegex(SystemExit, "Evaluation plan changed"):
            self.invoke(*args)
        self.assertEqual(self.reads, ["train-ic", "train-spr"])
        self.assertNotIn((TRAIN_IC, TRAIN_SPR), self.fits)

    def test_bad_digest_and_nested_are_training_only(self):
        with self.assertRaisesRegex(SystemExit, "Neither test cohort"):
            self.invoke("--expect-selection", "0" * 64)
        self.assertEqual(self.reads, ["train-ic", "train-spr"])
        self.assertFalse(self.output.exists())
        visits = []
        validate = confirm.Study.validate
        def watch(study, device):
            outer = set(study.icbhi.patients), set(study.sprsound.patients)
            begin = len(self.fits)
            result = validate(study, device)
            fits = self.fits[begin:]
            self.assertTrue(fits)
            for a, b in fits:
                self.assertTrue(a < outer[0] and b < outer[1])
            visits.append((outer, fits))
            return result
        with patch.object(confirm.Study, "validate", watch):
            self.invoke("--stress-test")
        full, reruns = visits[0], visits[1:]
        self.assertEqual(full[0], (TRAIN_IC, TRAIN_SPR))
        self.assertEqual(len(reruns), 5)
        # The first five models are the grouped outer predictions. Each
        # re-selection must see exactly the patients fitted by its outer model.
        self.assertEqual([outer for outer, fits in reruns], full[1][:5])
        self.assertEqual(self.reads, ["train-ic", "train-spr"])
        self.assertEqual([p.name for p in self.output.iterdir()], ["confirmation_stress.json"])
        report = as_json((self.output / "confirmation_stress.json").read_text())
        self.assertNotIn("icbhi", report)
        self.assertNotIn("sprsound", report)
        stress = report["stress_test"]
        folds = stress["outer_folds"]
        self.assertEqual(len(folds), 5)
        for source, n in (("icbhi", 264), ("sprsound", 48)):
            for rule, row in stress[source].items():
                c = row["confusion"]
                self.assertEqual(sum(c.values()), n)
                for key in c:
                    subtotal = sum(f[source]["decisions"][rule]["confusion"][key] for f in folds)
                    self.assertEqual(subtotal, c[key])

    def test_unavailable_primary_stops_before_refit_or_evaluation(self):
        choose = confirm_validation.cycle_thresholds
        for key in ("primary", "transfer_primary"):
            def without_primary(*args):
                cuts, row = choose(*args)
                return {**cuts, key: None}, row
            with self.subTest(key=key), patch.object(confirm_validation, "cycle_thresholds", without_primary):
                with self.assertRaisesRegex(SystemExit, "Primary training cutoff unavailable"):
                    self.invoke()
                self.assertEqual(self.reads, ["train-ic", "train-spr"])
                self.assertNotIn((TRAIN_IC, TRAIN_SPR), self.fits)
                self.assertFalse(self.output.exists())

    def test_event_strict_unavailable_still_serializes(self):
        self.no_event_cut = True
        r = self.full()
        self.assertIsNone(r["validation"]["sprsound_cutoffs"]["strict"])
        self.assertIsNone(r["sprsound"]["decisions"]["strict"])


if __name__ == "__main__":
    unittest.main()
