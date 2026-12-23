"""A second, jointly trained copy of the compressed-spectrogram network."""

from dataclasses import dataclass

import numpy as np
import torch

from . import detector, network, spectrogram
from .auxiliary import StethoscopeData, WINDOW_LENGTHS


@dataclass
class Supplement:
    """Only fitting dates from the external corpus are accessible to training."""

    images: torch.Tensor
    labels: np.ndarray
    summary: dict


def prepare(source: StethoscopeData) -> Supplement:
    """Stream variable-length windows through the same transform as ICBHI."""
    examples = list(source.training_windows())  # PCM slices share the original buffer.
    if not examples:
        raise ValueError("No usable auxiliary training windows")
    labels = np.array([label for _, label in examples])
    if not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError("Expected auxiliary examples from both classes")
    shape = (len(labels), 3, spectrogram.BINS, spectrogram.PADDED_STEPS)
    images = np.empty(shape, dtype=np.float16)
    for i, (pcm, _) in enumerate(examples):
        images[i] = spectrogram.compressed(pcm.astype(np.float32) / 32768.0)

    # Names and shifted dates never enter the model or the published report.
    fit = ~source.development
    days = np.unique(source.dates[fit])
    reserved_days = np.unique(source.dates[~fit])
    if np.intersect1d(days, reserved_days).size:
        raise ValueError("Overlapping auxiliary date groups")
    summary = {
        "fit_recordings": int(fit.sum()),
        "fit_date_groups": len(days),
        "reserved_recordings": int((~fit).sum()),
        "reserved_date_groups": len(reserved_days),
        "training_windows": len(labels),
        "positive_windows": int(labels.sum()),
        "ambiguous_fit_windows_skipped": int(fit.sum()) * len(WINDOW_LENGTHS) - len(labels),
    }
    return Supplement(torch.from_numpy(images), labels, summary)


@dataclass
class JointDetector:
    original: detector.Detector
    snapshots: list[network.WheezeNet]

    def components(self, inputs):
        parts = self.original.components(inputs)
        compressed = inputs.tensor("compressed", self.original.device)
        parts["joint"] = network.predict(self.snapshots, compressed).astype(float)
        return parts


def fit(inputs, labels, supplement, device):
    """Train the reference branches and a second network with extra audio."""
    original = detector.fit(inputs, labels, device)
    snapshots = network.fit(
        inputs.tensor("compressed", device), labels, network.RECIPES["compressed"],
        supplement=(supplement.images, supplement.labels),
    )
    return JointDetector(original, snapshots)
