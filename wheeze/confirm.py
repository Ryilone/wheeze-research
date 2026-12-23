"""Evaluate the timed detector and two acoustic confirmation rules on unseen patients."""

import json
import sys
from contextlib import redirect_stdout
from dataclasses import dataclass
from zipfile import ZipFile

import numpy as np

from . import (
    assessment, auxiliary, confirmation, confirm_validation, detector, event_images, events,
    evidence, fetch_hf, fetch_spr, goal, interference, joint, ordering, phase, protocol, spr,
    temporal, time_validation, timing, transfer_validation,
)
from .cli import arguments, provenance
from .confirmation_figure import figure
from .data import CycleSet, partition, read_cycles, split_audit
from .fetch import ARCHIVE, SPLIT
from .metrics import confusion, decision_metrics, microphone_summary, subgroup_summary

TRANSFER_PRIMARY = {"tp": 430, "fp": 444, "fn": 176, "tn": 1823}


def _events(source):
    return {
        "recordings": source.recordings,
        "recordings_with_events": len(np.unique(source.rec)),
        "patients_with_events": len(np.unique(source.patients)),
        "patients_with_wheeze": len(np.unique(source.patients[source.y == 1])),
        "events": len(source.y),
        "positive_events": int(source.y.sum()),
        "prevalence": float(source.y.mean()),
    }


@dataclass
class Study:
    cycles: CycleSet
    features: detector.Inputs
    quiet: np.ndarray
    supplement: joint.Supplement
    icbhi: time_validation.Cohort
    stethoscope: temporal.Training
    sprsound: time_validation.Cohort
    support: phase.Confirmation
    controls: tuple[phase.Confirmation, phase.Confirmation]
    reference_rows: np.ndarray

    def validate(self, device):
        parts = {}
        transfer, folds, _ = transfer_validation.validate(
            self.features, self.cycles, self.quiet, self.supplement, device, components=parts,
        )
        training = self.icbhi, self.stethoscope, self.sprsound
        scores, events, grouped, correction = confirm_validation.cross_fit(
            self.cycles, parts, self.quiet, self.support, training, device,
            self.features.periodic, self.reference_rows,
        )
        report = confirm_validation.select(
            self.cycles, self.sprsound, folds, scores, events, transfer, self.support, self.controls,
            correction.reference,
        )
        return report, folds, grouped, events["grouped"], correction

    def refit(self, device):
        print("Refitting on all training patients ...", flush=True)
        previous = joint.fit(self.features, self.cycles.y, self.supplement, device)
        snapshots = temporal.fit(
            self.icbhi.prepare(device), self.stethoscope, self.sprsound.prepare(device)
        )
        return previous, snapshots


def prepare(archive, split_text, directory, device):
    """Use only the repaired ICBHI training partition and public training supplements."""
    train, test = partition(archive, split_text)
    print(f"Preparing {len(train)} ICBHI training recordings ...", flush=True)
    cycles = read_cycles(archive, train)
    mapping = events.read_training(archive, split_text, directory / "events")
    first, disputes = timing.icbhi(cycles, mapping)
    support = phase.measure(
        cycles.signals, cycles.stems, cycles.bounds, edges=first.images.edges,
    )
    controls = tuple(phase.measure(cycles.signals, cycles.stems, cycles.bounds, control=kind)
                     for kind in (True, "frequency"))
    print("Preparing HF_Lung_V1 fitting dates ...", flush=True)
    source = auxiliary.read_steth(directory / "hf-lung" / "train")
    supplement = joint.prepare(source)
    hf, reserved = timing.stethoscope(source)
    if not np.array_equal(hf.labels, supplement.labels):
        raise ValueError("The two models do not share the same auxiliary training labels")
    stethoscope = temporal.Training.prepare(hf, device)
    del source, hf, reserved
    print("Preparing SPRSound training events ...", flush=True)
    external = spr.read_events(directory / "sprsound", "train")
    second = timing.sprsound(external)
    study = Study(
        cycles, detector.transform(cycles.signals),
        evidence.quiet_rates(cycles.signals, cycles.stems), supplement,
        time_validation.Cohort(first, cycles.patients), stethoscope,
        time_validation.Cohort(second, external.patients), support, controls, ~external.held,
    )
    metadata = {
        "split": split_audit(archive, split_text, train, test),
        "icbhi_train": cycles.describe(),
        "timing_disagreements": disputes,
        "hf_lung": supplement.summary,
        "sprsound_train": _events(external),
        "sprsound_for_icbhi_reference": {
            "events": int(study.reference_rows.sum()),
            "positive_events": int(external.y[study.reference_rows].sum()),
            "patients_with_events": len(np.unique(external.patients[study.reference_rows])),
        },
    }
    return study, metadata, test


def _check_disjoint(train, test):
    if np.intersect1d(train, test).size:
        raise ValueError("A patient appears in both partitions")


def _scores(signals, stems, bounds, previous, snapshots, correction):
    """Use exactly the same outcome-free path for actual and generated cycles."""
    images = event_images.transform(signals, stems)
    frames = temporal.predict(snapshots, images.pixels)
    support = phase.measure(signals, stems, bounds, edges=images.edges)
    features = detector.transform(signals)
    parts = previous.components(features)
    quiet = evidence.quiet_rates(signals, stems)
    return correction.score(
        confirmation.Predictions(parts, frames), quiet, images, support,
        features.periodic, stems, bounds,
    )


def _icbhi(test, previous, snapshots, correction, cuts, repeats):
    scores = _scores(test.signals, test.stems, test.bounds, previous, snapshots, correction)
    baseline = scores.transfer >= cuts["transfer_primary"]
    strict_gate = (scores.transfer >= cuts["transfer_strict"] if cuts["transfer_strict"] is not None
                   else np.zeros(len(test.y), dtype=bool))
    calls = confirmation.decisions(scores, cuts)
    result = {
        "test": test.describe(),
        "patient_overlap": 0,
        "ranking": assessment.ranking(test.y, scores.primary),
        "predictions_sha256": assessment.prediction_digest(scores.primary, calls),
        "previous_ranking": assessment.ranking(test.y, scores.transfer),
        "always_negative": decision_metrics(confusion(test.y, np.zeros(len(test.y), bool))),
        "previous": assessment.assess(test, baseline, repeats=repeats),
        "transfer_strict_gate": assessment.summarize(test.y, strict_gate, test.patients),
        "frozen_transfer_reference": dict(TRANSFER_PRIMARY),
        "decisions": {},
    }
    # The expert crackle flag is for error analysis after all predictions.
    crackles = np.where(test.crackles == 1, "present", "absent")
    for key, positive in calls.items():
        row = assessment.assess(test, positive, reference=baseline, repeats=repeats)
        row["by_device"] = assessment.device_counts(test, positive)
        row["by_crackle"] = subgroup_summary(test.y, test.patients, crackles, positive)
        row["goal_vs_transfer"] = goal.check(row["confusion"], TRANSFER_PRIMARY)
        row["goal_vs_transfer_rerun"] = goal.check(row["confusion"], result["previous"]["confusion"])
        row["goal_vs_icbhi_only"] = goal.check(row["confusion"], goal.REFERENCE)
        result["decisions"][key] = row
    result["previous_reproduced"] = result["previous"]["confusion"] == TRANSFER_PRIMARY
    if not result["previous_reproduced"]:
        print("Warning: the transfer counts changed. Paired differences use the rerun. "
              "The goal uses the frozen reference.", file=sys.stderr)
    # The strict acoustic gate can remove transfer calls only. The primary
    # rule can recover misses and is the candidate for simultaneous gains.
    result["precision_target"] = {
        "deciding_rule": "strict",
        "met": result["decisions"]["strict"]["nonempty_zero_false_alarms"],
    }
    result["goal"] = {
        "deciding_rule": "primary",
        **result["decisions"]["primary"]["goal_vs_transfer"],
    }
    # Count what was attainable by thresholding the frozen primary ranking.
    # This retrospective diagnostic returns no cutoff and changes no decisions.
    result["descriptive_ranking_limits"] = goal.ranking(test.y, scores.primary, TRANSFER_PRIMARY)
    result["descriptive_evidence_limits"] = ordering.evidence_limits(
        test.y, scores.decision_inputs(), TRANSFER_PRIMARY,
    )
    # Only after decisions have been made, audit how many came from recordings
    # with a simultaneously observed second channel.
    result["microphones"] = {
        key: microphone_summary(test, mask.astype(float), {"calls": {"threshold": 0.5}})
        for key, mask in calls.items()
    }
    return result


def _sprsound(test, snapshots, cuts, repeats):
    images = event_images.transform(test.signals, test.rec)
    frames = temporal.predict(snapshots, images.pixels)
    scores = confirmation.event_scores(frames, images.valid)
    calls = confirm_validation.event_calls(scores, cuts)
    result = {
        "test": _events(test),
        "content_sha256": test.content_sha256,
        "patient_overlap": 0,
        "ranking": assessment.ranking(test.y, scores),
        "predictions_sha256": assessment.prediction_digest(scores, calls),
        "decisions": {},
    }
    for key, positive in calls.items():
        if positive is None:
            result["decisions"][key] = None
            continue
        row = assessment.assess(test, positive, repeats=repeats)
        row["by_event_type"] = {
            str(name): {
                "events": int((test.kind == name).sum()),
                "calls": int(positive[test.kind == name].sum()),
            } for name in np.unique(test.kind)
        }
        result["decisions"][key] = row
    return result


def run(archive, split_text, directory, *, device, validation_only=False,
        expected_selection=None, expected_plan=None, stress=False, repeats=2000):
    """Select on training data and enforce requested digests before either test read."""
    study, report, test_stems = prepare(archive, split_text, directory, device)
    selection, folds, predictions, events, correction = study.validate(device)
    digest = selection["selection_sha256"]
    print(f"Training selection SHA-256 {digest}", flush=True)
    if expected_selection is not None and expected_selection != digest:
        raise ValueError("Training selection changed. Neither test cohort was opened.")
    report["validation"] = selection
    report["provenance"] = _provenance(device)
    if expected_plan is not None:
        plan_digest = protocol.sha256(protocol.render(report))
        print(f"Evaluation plan SHA-256 {plan_digest}", flush=True)
        if expected_plan != plan_digest:
            raise ValueError("Evaluation plan changed. Neither test cohort was opened.")
    if stress:
        from .confirm_stress import nested
        report["stress_test"] = nested(study, device, folds, predictions, events)
    if validation_only or stress:
        return report

    cuts = selection["cutoffs"]
    if cuts["transfer_primary"] is None or cuts["primary"] is None:
        raise ValueError("Primary training cutoff unavailable. Neither test cohort was opened.")
    # Verify the pinned inter-subject cache before spending time on the final
    # fit or scoring either cohort. The loader checks paths and bytes again.
    fetch_spr.verify_cohort(directory / "sprsound", "inter")
    previous, snapshots = study.refit(device)
    print("Validating patient separation on both test cohorts ...", flush=True)
    test = read_cycles(archive, test_stems)
    _check_disjoint(study.cycles.patients, test.patients)
    external = spr.read_events(directory / "sprsound", "inter")
    _check_disjoint(study.sprsound.patients, external.patients)
    print("Evaluating all held-out ICBHI cycles ...", flush=True)
    report["icbhi"] = _icbhi(test, previous, snapshots, correction, cuts, repeats)
    print("Evaluating SPRSound inter-subject events separately ...", flush=True)
    report["sprsound"] = _sprsound(external, snapshots, selection["sprsound_cutoffs"], repeats)
    print("Checking synthetic interference separately ...", flush=True)

    def classify(signals, stems, bounds):
        raw = _scores(signals, stems, bounds, previous, snapshots, correction)
        return {"transfer": raw.transfer >= cuts["transfer_primary"], **confirmation.decisions(raw, cuts)}

    report["synthetic_interference"] = interference.evaluate(classify)
    return report


def _provenance(device):
    return {
        **provenance(device),
        "icbhi_event_manifest_sha256": events.MANIFEST,
        "hf_lung": {"commit": fetch_hf.COMMIT, "manifest_sha256": fetch_hf.STETH_SHA256},
        "sprsound": {
            "commit": fetch_spr.COMMIT, "file_lists_sha256": fetch_spr.SELECTION_SHA256,
            "training_content_sha256": fetch_spr.CONTENT_SHA256["train"],
        },
    }


def chart(report):
    result = report["icbhi"]
    return figure({
        "ICBHI ensemble": dict(goal.REFERENCE),
        "Transfer": result["previous"]["confusion"],
        "Timed model, primary": result["decisions"]["primary"]["confusion"],
        "Confirmed": result["decisions"]["confirmed"]["confusion"],
        "Strict": result["decisions"]["strict"]["confusion"],
    })


def main():
    args = arguments("wheeze.confirm", __doc__, transfer=True)
    data = args.data_dir
    split = (data / SPLIT.name).read_text(encoding="utf-8")
    with ZipFile(data / ARCHIVE.name) as archive, redirect_stdout(sys.stderr):
        try:
            report = run(
                archive, split, data, device=args.device, validation_only=args.validation_only,
                stress=args.stress_test, expected_selection=args.expect_selection,
                expected_plan=args.expect_plan,
            )
        except (ValueError, OSError) as exc:
            sys.exit(f"Evaluation stopped. {exc}\nSee the README for input and selection checks.")
    contents = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.validation_only and not args.stress_test:
        print(contents, end="")
        return
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if args.stress_test:
        (out / "confirmation_stress.json").write_text(contents, encoding="utf-8")
        print(f"Saved training-only results in {out / 'confirmation_stress.json'}")
        return
    (out / "confirmation.json").write_text(contents, encoding="utf-8")
    (out / "confirmation.svg").write_text(chart(report), encoding="utf-8")
    print(f"Saved {out / 'confirmation.json'} and {out / 'confirmation.svg'}")
    for source in ("icbhi", "sprsound"):
        for name, row in report[source]["decisions"].items():
            if row is None:
                print(source, name, "training cutoff unavailable")
            else:
                print(source, name, row["confusion"], row["metrics"])


if __name__ == "__main__":
    main()
