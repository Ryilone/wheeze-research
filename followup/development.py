"""Training-only screening, including simulated channels and reserved HF_Lung dates."""

import numpy as np

from wheeze import auxiliary
from wheeze.metrics import confusion
from . import acoustics, channel, rules, selection, training

# Reference in reports/confirmation_plan.json, chosen without test recordings.
REFERENCE = "73c073cb059d7b36b58ebc42b16242d98b3f77caee5e9675e38401b8b452bb00"


def reserved(directory):
    """Keep short ambiguous windows for acoustic context but never score their labels."""
    source = auxiliary.read_steth(directory / "hf-lung" / "train")
    if np.intersect1d(source.dates[source.development], source.dates[~source.development]).size:
        raise ValueError("An HF_Lung date was used for fitting and development")
    rows = source.development.repeat(5)
    signals = source.windows[rows].astype(np.float32) / 32768
    stems = np.array([f"{k // 5}_1_0_sc_hf" for k in range(len(signals))])
    starts = np.arange(len(signals)) % 5 * 3.0
    return signals, stems, np.column_stack((starts, starts + 3)), source.labels[rows], source.valid[rows]


def stress(study, directory, device, fit, eligible):
    models = training.refit_grouped(study, device, fit)
    x = study.cycles
    clean = training.score(x.signals, x.stems, x.bounds, models, fit.correction,
                           folds=fit.folds, ridge="ridge" in eligible)
    original = fit.views["grouped"]
    for k, values in vars(original.scores).items():
        if not np.array_equal(values, getattr(clean.scores, k)):
            raise ValueError(f"Clean stress replay differs on {k}")
    for k in ("same_time", "conservative", "ridge"):
        if not np.array_equal(getattr(clean, k), getattr(original, k)):
            raise ValueError(f"Clean evidence differs on {k}")
    counts = {}

    def evaluate(key, signals, stems, bounds, y, valid, folds=None):
        print(f"Scoring training challenge on {key} ...", flush=True)
        row = training.score(signals, stems, bounds, models, fit.correction,
                             folds=folds, ridge="ridge" in eligible)
        results = {}
        for name in eligible:
            calls = rules.strict(row, name, rules.NOMINATED[name])
            results[name] = confusion(y[valid], calls[valid])
        return results

    for name in ("degraded", "combined"):
        counts[name] = evaluate(name, channel.altered(x, name), x.stems, x.bounds,
                                x.y, np.ones(len(x.y), bool), fit.folds)
    counts["hf"] = evaluate("hf", *reserved(directory))
    return counts


def run(study, directory, device, expected=REFERENCE):
    """Reproduce the fixed nominations before running the two nested checks."""
    x = study.cycles
    ridges = np.array([acoustics.ridge(s) for s in x.signals])
    fit = training.cross_fit(study, device, screen=True, ridge_values=ridges)
    if fit.digest != expected:
        raise ValueError("Base calibration changed. Check the timed training fingerprint.")
    result = selection.screen(fit.views, fit.cuts, x)
    eligible = [k for k, r in result["precision"].items() if r["eligible"]]
    if (set(eligible) != {"robust", "ridge"} or result["detection_finalist"] != "crossdomain"):
        raise ValueError("Clean screen did not reproduce. No new candidates will be substituted.")
    fitted = {}
    for family in eligible:
        settings = rules.fit(list(fit.views.values()), fit.cuts, x.y, x.patients, family)
        if (settings["detection"] != rules.NOMINATED["crossdomain"]
                or settings["precision"] != rules.NOMINATED[family]):
            raise ValueError("Development calibration differs from the nominated settings")
        fitted[family] = settings
    result["stress"] = stress(study, directory, device, fit, eligible)
    family = selection.pick_precision(result["precision"], result["stress"])
    result["precision_finalist"] = family
    result["settings"] = fitted[family]
    result["base_selection_sha256"] = fit.digest
    return result
