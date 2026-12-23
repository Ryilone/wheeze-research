"""Separate diagnostic on reserved HF_Lung_V1 dates used during development."""

import numpy as np

from . import detector, evidence
from .metrics import confusion, metrics


def compare(source, fitted, selection):
    """Apply the frozen ICBHI decisions to fixed windows on reserved clips.

    Each clip supplies all five windows as context, even when a short event
    makes one window's target ambiguous. Labels only filter the final counts.
    The auxiliary data has no reliable patient identifiers.
    """
    clips = int(source.development.sum())
    summary = {
        "purpose": "Development check on clips used to compare model designs",
        "grouping": "Shifted recording date. Patient identity is unavailable.",
        "recordings": clips,
        "date_groups": len(np.unique(source.dates[source.development])),
        "window_seconds": 3,
    }
    if not clips:
        return {**summary, "unavailable": "No reserved dates"}
    reserved = source.development.repeat(5)
    signals = source.windows[reserved].astype(np.float32) / 32768.0
    # The generic session scorer only needs a unique group per clip.
    stems = np.repeat([f"{i}_clip_X_sc_A" for i in range(clips)], 5)
    starts = np.tile(np.arange(0, 15, 3), clips)
    bounds = np.column_stack([starts, starts + 3])
    parts = fitted.components(detector.transform(signals))
    quiet = evidence.quiet_rates(signals, stems)
    _, previous = detector.combine(parts, stems, bounds)
    _, bounded, final = evidence.stages(parts, stems, bounds, quiet)

    valid = source.valid[reserved]
    y = source.labels[reserved][valid]

    def evaluate(scores, cut):
        if cut is None:
            return None
        threshold = cut["threshold"]
        z = scores[valid]
        return {
            "threshold": threshold,
            "confusion": confusion(y, z >= threshold),
            "metrics": metrics(y, z, threshold) if np.unique(y).size == 2 else None,
        }

    controls = selection["controls_on_complete_recordings"]
    return {
        **summary,
        "all_windows": len(valid),
        "ambiguous_windows_excluded_from_metrics": int((~valid).sum()),
        "scored_windows_with_binary_targets": len(y),
        "positive_windows": int(y.sum()),
        "previous": evaluate(previous, selection["previous_primary"]),
        "without_corroboration_strict": evaluate(
            bounded, controls["without_corroboration"]["strict"]
        ),
        **{name: evaluate(final, cut) for name, cut in selection["cutoffs"].items()},
    }
