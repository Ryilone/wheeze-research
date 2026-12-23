"""Fit complementary acoustic models and combine their continuous scores."""

from dataclasses import dataclass

import numpy as np
import torch

from . import network, periodicity, spectrogram
from .context import session_scores

VIEWS = {"contrast": spectrogram.contrast, "compressed": spectrogram.compressed}


@dataclass
class Inputs:
    """Precomputed cycle-local features. No labels, subject IDs or recorder IDs."""

    periodic: np.ndarray
    images: dict[str, list[np.ndarray]]

    def take(self, indices):
        # Nested folds can share the read-only images. Copying every selected
        # spectrogram at both levels would require several additional gigabytes.
        rows = np.arange(len(self.periodic))[indices]
        return Inputs(
            self.periodic[rows],
            {name: [images[i] for i in rows] for name, images in self.images.items()},
        )

    def tensor(self, name, device):
        """Materialize one selected view at a time, keeping its compact dtype."""
        return torch.as_tensor(np.stack(self.images[name]), device=device)


def transform(signals):
    """No fitted parameters. Every transform acts on one waveform at a time."""
    periodic = np.stack([periodicity.features(x) for x in signals])
    images = {
        name: [np.ascontiguousarray(view(x)) for x in signals]
        for name, view in VIEWS.items()
    }
    return Inputs(periodic, images)


@dataclass
class Detector:
    tones: periodicity.PeriodicityModel
    networks: dict[str, list[network.WheezeNet]]
    device: str

    def components(self, inputs):
        scores = {"periodicity": self.tones.scores(inputs.periodic)}
        for name, models in self.networks.items():
            scores[name] = network.predict(models, inputs.tensor(name, self.device)).astype(float)
        return scores


def fit(inputs, y, device):
    """Fit on exactly the supplied training rows. Validation labels are never needed."""
    tones = periodicity.fit(inputs.periodic, y)
    models = {}
    for name in inputs.images:
        models[name] = network.fit(inputs.tensor(name, device), y, network.RECIPES[name])
    return Detector(tones, models, device)


def combine(components, stems, bounds):
    """Blend locally before pooling. Metadata only determines which scores can meet."""
    neural = np.mean([components[name] for name in VIEWS], axis=0)
    # Give equal weight to the spectral and periodicity views.
    local = 0.5 * neural + 0.5 * components["periodicity"]
    return local, session_scores(local, stems, bounds)
