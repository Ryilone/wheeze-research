"""Run the ICBHI logistic baseline on CPU with NumPy, SciPy and scikit-learn."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from wheeze import data, features, model
from wheeze.fetch import ARCHIVE, SPLIT
from wheeze.metrics import confusion, diagnostics, metrics


def run(archive, split, *, validation_only=False):
    """Use expert cycle boundaries and keep every patient on one side."""
    fitting_files, test_files = data.partition(archive, split)
    train = data.read_cycles(archive, fitting_files)
    x, names = features.matrix(train.signals)

    # Fit scalers and classifiers inside five patient folds. Choose the feature
    # set and penalty by average precision, then an F1 cutoff on the same folds.
    columns, selection = model.select(x, train.y, train.patients, names)
    report = {
        "split": data.split_audit(archive, split, fitting_files, test_files),
        "train": train.describe(),
        "validation": selection,
    }
    if validation_only:
        return report

    chosen = selection["selected"]
    classifier = model.fit(x[:, columns], train.y, chosen["penalty"])
    threshold = chosen["threshold"]

    test = data.read_cycles(archive, test_files)
    if set(train.patients).intersection(test.patients):
        raise ValueError("Overlapping patients")
    z, test_names = features.matrix(test.signals)
    if test_names != names:
        raise ValueError("Baseline columns changed")
    scores = classifier.predict_proba(z[:, columns])[:, 1]
    report.update({
        "test": test.describe(),
        "threshold": threshold,
        "confusion": confusion(test.y, scores >= threshold),
        "metrics": metrics(test.y, scores, threshold),
        "diagnostics": diagnostics(
            test.y, scores, test.patients, test.devices, test.crackles, threshold
        ),
    })
    return report


def main():
    parser = argparse.ArgumentParser(prog="python -m examples.baseline", description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--validation-only", action="store_true",
                        help="Select the model without opening any test recording")
    args = parser.parse_args()
    try:
        for source in (ARCHIVE, SPLIT):
            source.verify(args.data_dir / source.name)
        split = (args.data_dir / SPLIT.name).read_text(encoding="utf-8")
        with ZipFile(args.data_dir / ARCHIVE.name) as archive:
            result = run(archive, split, validation_only=args.validation_only)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Cannot run the baseline. {exc}\nSee the README for data access.\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
