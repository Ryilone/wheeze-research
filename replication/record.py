"""Link the study plan, model, input bytes, predictions and results without ML imports."""

import json
import math
import re
from pathlib import Path

from wheeze import fetch_spr, protocol

from . import catalog

ROOT = Path(__file__).resolve().parents[1]
TRAINING = "replication_training.json"
RECEIPT = "replication_inputs.json"
PREDICTIONS = "replication_predictions.json"
RESULT = "replication.json"
FILES = (TRAINING, RECEIPT, PREDICTIONS, RESULT)
YEARS = tuple(map(str, catalog.YEARS))


def sources(root=ROOT):
    """Hash all code that can affect fitting, eligibility, prediction or evaluation."""
    paths = [*sorted((root / "wheeze").glob("*.py")), *sorted((root / "replication").glob("*.py")),
             root / "requirements.txt", root / "docs" / "replication-plan.md"]
    return {p.relative_to(root).as_posix(): protocol.sha256(p.read_bytes()) for p in paths}


def render(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()


def fingerprint(value):
    return protocol.sha256(render(value))


def save(directory, name, value, *, expected=None):
    """Write only new files, checking any expected digest before publishing the record."""
    data = render(value)
    digest = protocol.sha256(data)
    if expected is not None and expected != digest:
        raise ValueError(f"Unexpected fingerprint for {name}")
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (directory / name).open("xb") as stream:
        stream.write(data)
    print(f"{name} SHA-256 {digest}", flush=True)
    return digest


def read(directory, name, expected=None):
    data = (directory / name).read_bytes()
    if expected is not None and protocol.sha256(data) != expected:
        raise ValueError(f"Unexpected fingerprint for {name}")
    value = json.loads(data)
    if data != render(value):
        raise ValueError(f"Unexpected encoding for {name}")
    return value


def is_digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def earlier(directory, root=ROOT):
    """Take published cutoffs and the old score digest, never a new patient selection."""
    paths = [directory / f"confirmation{part}.json" for part in ("_plan", "_stress", "")]
    plan, training, report = [json.loads(p.read_bytes()) for p in paths]
    if (paths[0].read_bytes() != protocol.render(training, root)
            or any(protocol.canonical(training[k]) != protocol.canonical(report[k])
                   for k in protocol.SHARED)
            or report["sprsound"]["content_sha256"] != fetch_spr.CONTENT_SHA256["inter"]):
        raise ValueError("The timed model plan, training and evaluation disagree")
    cuts = plan["sprsound_cutoffs"]
    digest = report["sprsound"]["predictions_sha256"]
    if (set(cuts) != {"primary", "strict"} or not is_digest(digest)
            or not all(type(x) in (int, float) and math.isfinite(x) for x in cuts.values())
            or cuts["primary"] > cuts["strict"]):
        raise ValueError("The reference requires two ordered finite cutoffs and a prediction digest")
    return {
        "reports_sha256": {p.name: protocol.sha256(p.read_bytes()) for p in paths},
        "cutoffs": cuts, "inter_predictions_sha256": digest,
    }


def design():
    return {
        "commit": fetch_spr.COMMIT,
        "prior_wav_list_sha256": catalog.PRIOR_SHA256,
        "years": {
            str(year): {
                "file_list_sha256": catalog.SELECTION_SHA256[year],
                "pairs": total, "missing_id": missing, "eligible": total - missing,
                "children": children,
            }
            for year, (total, missing, children) in catalog.COUNTS.items()
        },
    }


def check_plan(training, reference, root=ROOT):
    if (training["sources_sha256"] != sources(root) or training["cohort"] != design()
            or training["earlier"] != earlier(reference, root)
            or training["reproduced_inter_sha256"] != training["earlier"]["inter_predictions_sha256"]
            or training["cutoffs"]["reference"] != training["earlier"]["cutoffs"]
            or training["cutoffs"]["challenger"] != training["validation"]["calibration_cutoffs"]["challenger"]):
        raise ValueError("Study plan, source files, earlier model or training choices changed")
    weights = training["parameters_sha256"]
    parts = [weights["timed"], weights["margins"], *weights["classifiers"]]
    if len(parts) != 5 or not all(map(is_digest, parts)) or len(set(parts)) != len(parts):
        raise ValueError("Missing or repeated model fingerprints")


def receipt(training, content):
    if set(content) != set(YEARS) or not all(map(is_digest, content.values())):
        raise ValueError("Expected verified content for all three years")
    return {"training_sha256": fingerprint(training), "commit": fetch_spr.COMMIT,
            "content_sha256": content}
