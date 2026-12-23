"""Compare the earlier timed network with one model adding local acoustic evidence."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from scipy.special import logsumexp
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from wheeze import event_images, spr
from wheeze.protocol import canonical

from . import acoustics, network, reference

SEEDS = (2026, 2027, 2028)
MODELS = ("reference", "challenger")


def categories(kind):
    """Normal, crackles, other musical sounds and wheeze (including mixed events)."""
    if kind.ndim != 1 or not set(kind).issubset(spr.KNOWN):
        raise ValueError("Unknown training event category")
    labels = np.zeros(len(kind), dtype=np.int64)
    labels[np.isin(kind, ["Fine Crackle", "Coarse Crackle"])] = 1
    labels[np.isin(kind, ["Stridor", "Rhonchi"])] = 2
    labels[np.isin(kind, sorted(spr.POSITIVE))] = 3
    return labels


@dataclass(repr=False)
class Features:
    """Acoustic inputs. The first representation uses a within-file background."""

    timed: event_images.Images
    pixels: np.ndarray
    profiles: np.ndarray

    @classmethod
    def build(cls, signals, timed):
        if len(signals) != len(timed.pixels):
            raise ValueError("Expected one reference image per event")
        pixels = np.stack([acoustics.view(x) for x in signals])
        return cls(timed, pixels, acoustics.profiles(pixels))

    def take(self, rows):
        return Features(self.timed.take(rows), self.pixels[rows], self.profiles[rows])


def _fingerprint(arrays):
    """Commit to ordered parameters without saving weights or individual predictions."""
    digest = sha256()
    for key, value in arrays:
        array = np.asarray(value)
        if array.dtype.kind not in "iuf" or not np.isfinite(array).all():
            raise ValueError("Invalid fitted parameter")
        data = array.astype(array.dtype.newbyteorder("<"), copy=False)
        digest.update(canonical([key, data.dtype.str, data.shape, data.nbytes]) + b"\n")
        digest.update(data.tobytes())
    return digest.hexdigest()


def _weights(snapshots):
    for index, net in enumerate(snapshots):
        for key, tensor in sorted(net.state_dict().items()):
            yield f"{index}/{key}", tensor.detach().cpu().numpy()


@dataclass(repr=False)
class Margins:
    scaler: StandardScaler
    general: SVC
    specialist: SVC

    @classmethod
    def fit(cls, profiles, labels):
        """The second SVM compares wheeze with just rhonchi and stridor."""
        scale = StandardScaler().fit(profiles)
        x = scale.transform(profiles)
        y = (labels == 3).astype(np.int8)
        musical = labels >= 2
        if not (labels == 2).any() or not y.any():
            raise ValueError("Both types of musical sounds are needed in the fitting fold")
        general = SVC(C=4, class_weight={0: 1, 1: 2}).fit(x, y)
        special = SVC(C=3, class_weight={0: 4, 1: 1}).fit(x[musical], y[musical])
        return cls(scale, general, special)

    def predict(self, profiles):
        x = self.scaler.transform(profiles)
        return self.general.decision_function(x), self.specialist.decision_function(x)

    def parameters(self):
        yield "mean", self.scaler.mean_
        yield "scale", self.scaler.scale_
        for name, svm in (("general", self.general), ("specialist", self.specialist)):
            yield name + "/gamma", svm._gamma
            for key in ("support_vectors_", "dual_coef_", "intercept_", "classes_", "n_support_"):
                yield name + "/" + key, getattr(svm, key)


def combine(timed, general, musical, logits):
    """Both penalties reduce the combined score as evidence for wheeze weakens."""
    if (timed.ndim != 1 or logits.shape != (len(timed), 4)
            or general.shape != timed.shape or musical.shape != timed.shape
            or not all(np.isfinite(x).all() for x in (timed, general, musical, logits))):
        raise ValueError("Expected aligned finite scores")
    evidence = logits[:, 3] - logsumexp(logits[:, :3], axis=1)
    return (timed + 2 * general - np.logaddexp(0, 1 - 2 * musical)
            - np.logaddexp(0, 1 - evidence.astype(float)))


@dataclass(repr=False)
class Detector:
    timed: list
    margins: Margins
    classifiers: list

    @classmethod
    def fit(cls, supplement, targets, features, labels, train, device):
        """Only rows in the fitting mask enter the networks, scaler and SVMs."""
        if (train.shape != labels.shape or train.dtype.kind != "b" or not train.any()
                or len(features.pixels) != len(labels) or len(features.profiles) != len(labels)
                or not np.array_equal(np.unique(labels[train]), np.arange(4))
                or not np.array_equal(labels == 3, targets.labels)):
            raise ValueError("Expected a nonempty fitting mask and aligned training labels for all classes")
        timed = supplement.fit(targets.take(train), device)
        margins = Margins.fit(features.profiles[train], labels[train])
        classifiers = [network.fit(features.pixels[train], labels[train], device, seed)
                       for seed in SEEDS]
        return cls(timed, margins, classifiers)

    def predict(self, features):
        timed = reference.scores(self.timed, features.timed)
        general, musical = self.margins.predict(features.profiles)
        logits = np.mean([network.predict(nets, features.pixels) for nets in self.classifiers], axis=0)
        return {"reference": timed, "challenger": combine(timed, general, musical, logits)}

    def fingerprints(self):
        return {
            "timed": _fingerprint(_weights(self.timed)),
            "margins": _fingerprint(self.margins.parameters()),
            "classifiers": [_fingerprint(_weights(nets)) for nets in self.classifiers],
        }
