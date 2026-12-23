"""Refit the fixed detector, lock predictions, then join expert event types."""

import numpy as np

from wheeze import assessment, cli, confirm_validation, event_images, fetch_spr

from . import acquire, catalog, model, record, reference, releases, results, validation


def _catalog(directory):
    return fetch_spr._cached(directory, "tree.json", fetch_spr.TREE_LIMIT, catalog.catalog, None)


def _identical_reference(directory, detector, earlier):
    """Check only the original model on the 2022 inter-subject files."""
    cohort = fetch_spr.verify_cohort(directory, "inter")
    inputs = releases.load(directory, cohort.rows, set()).inputs
    images = event_images.transform(inputs.signals, inputs.recordings)
    scores = reference.scores(detector.timed, images)
    calls = confirm_validation.event_calls(scores, earlier["cutoffs"])
    digest = assessment.prediction_digest(scores, calls)
    if digest != earlier["inter_predictions_sha256"]:
        raise ValueError("The earlier SPRSound predictions did not reproduce")
    return digest


def _refit(study, directory, earlier):
    print("Refitting on all training children and checking the 2022 reference", flush=True)
    detector = study.fit(np.ones(len(study.y), dtype=bool))
    digest = _identical_reference(directory, detector, earlier)
    return detector, digest


def _environment(device):
    details = cli.provenance(device)
    details.pop("dataset")
    details["icbhi_inputs_sha256"] = details.pop("inputs_sha256")
    return details


def train(directory, device, reference_dir):
    """Later release metadata sets eligibility. No later payloads enter this stage."""
    spr = directory / "sprsound"
    _catalog(spr)
    earlier = record.earlier(reference_dir)
    sources = record.sources()
    print("Preparing training inputs", flush=True)
    study = validation.Study.prepare(directory, device)
    report, calls = validation.validate(study)
    # These intervals summarize fixed out-of-fold decisions, conditional on this fit.
    nested = results.paired(study.y, study.patients, np.full(len(study.y), 2022), calls)
    detector, digest = _refit(study, spr, earlier)
    training = {
        "sources_sha256": sources, "cohort": record.design(), "earlier": earlier,
        "reproduced_inter_sha256": digest, "environment": _environment(device),
        "parameters_sha256": detector.fingerprints(), "validation": report,
        "nested_comparison": nested,
        "cutoffs": {
            "reference": earlier["cutoffs"],
            "challenger": report["calibration_cutoffs"]["challenger"],
        },
    }
    record.check_plan(training, reference_dir)
    return training


def _score(detector, inputs, cutoffs):
    """No event types, patient identifiers or calendar years are model inputs."""
    images = event_images.transform(inputs.signals, inputs.recordings)
    features = model.Features.build(inputs.signals, images)
    scores = detector.predict(features)
    if any(scores[k].shape != (len(inputs.signals),) for k in model.MODELS):
        raise ValueError("Expected one score per event")
    return scores, validation.decisions(scores, cutoffs)


def predict(directory, groups, detector, training, inputs):
    """Use a single set of weights and cutoffs across all the later releases."""
    prior = [fetch_spr.verify_cohort(directory, part) for part in ("train", "inter")]
    seen = releases.prior_waves(directory, prior)
    if len(seen) != sum(len(group.rows) for group in prior):
        raise ValueError("Repeated decoded audio among the earlier training or test recordings")
    summary = {
        "training_sha256": record.fingerprint(training), "inputs_sha256": record.fingerprint(inputs),
        "parameters_sha256": detector.fingerprints(), "cutoffs": training["cutoffs"],
        "shared_patient_ids": 0, "repeated_decoded_waves": 0, "years": {},
    }
    predictions = {}
    for year in record.YEARS:
        print(f"Predicting {year} from sound and event boundaries", flush=True)
        batch = releases.load(directory, groups[int(year)], seen)
        scores, calls = _score(detector, batch.inputs, training["cutoffs"])
        row = results.Predictions(batch.patients, scores, calls)
        predictions[year] = row
        summary["years"][year] = {
            "audit": batch.audit, "predictions_sha256": row.fingerprints(),
        }
        del batch
    return summary, predictions


def evaluate(directory, out, device, training, inputs, reference_dir, expected=None):
    """Check weights and content, then write a prediction record before reading outcomes."""
    record.check_plan(training, reference_dir)
    if _environment(device) != training["environment"]:
        raise ValueError("Environment differs from the frozen training run")
    spr = directory / "sprsound"
    study = validation.Study.prepare(directory, device)
    detector, _ = _refit(study, spr, training["earlier"])
    del study
    if detector.fingerprints() != training["parameters_sha256"]:
        raise ValueError("Fitted parameters changed before reading the later releases")
    groups, content = acquire.verify(spr)
    if record.receipt(training, content) != inputs:
        raise ValueError("Input bytes differ from the acquisition record")
    summary, predictions = predict(spr, groups, detector, training, inputs)
    record.check_plan(training, reference_dir)
    digest = record.save(out, record.PREDICTIONS, summary, expected=expected)

    print("Predictions recorded for all releases. Joining the expert labels", flush=True)
    labels = {key: releases.outcomes(spr, groups[int(key)]) for key in record.YEARS}
    comparison = results.summarize(predictions, labels)
    years = {k: results.summarize({k: predictions[k]}, {k: labels[k]}) for k in record.YEARS}
    for year, values in years.items():
        if values["predictions_sha256"] != summary["years"][year]["predictions_sha256"]:
            raise ValueError("Predictions changed after opening outcomes")
    record.check_plan(training, reference_dir)
    return {
        "training_sha256": record.fingerprint(training), "inputs_sha256": record.fingerprint(inputs),
        "prediction_record_sha256": digest, "combined": comparison, "years": years,
    }
