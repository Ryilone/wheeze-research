"""Refit the earlier event network with fixed ICBHI and HF training supplements."""

from dataclasses import dataclass
from zipfile import ZipFile

import numpy as np

from wheeze import auxiliary, confirmation, events, spr, temporal, timing
from wheeze.data import partition, read_cycles
from wheeze.fetch import ARCHIVE, SPLIT


@dataclass(repr=False)
class Supplement:
    cycles: temporal.Training
    windows: temporal.Training

    def fit(self, examples, device):
        return temporal.fit(self.cycles, self.windows, temporal.Training.prepare(examples, device))


def prepare(directory, device):
    """The reference seed, training rows, order and data preprocessing are unchanged."""
    for item in (SPLIT, ARCHIVE):
        item.verify(directory / item.name)
    assignment = (directory / SPLIT.name).read_text(encoding="utf-8")
    with ZipFile(directory / ARCHIVE.name) as archive:
        train, _ = partition(archive, assignment)
        cycles = read_cycles(archive, train)
        annotations = events.read_training(archive, assignment, directory / "events")
    first, _ = timing.icbhi(cycles, annotations)
    second = timing.stethoscope(auxiliary.read_steth(directory / "hf-lung" / "train"))[0]
    supplement = Supplement(temporal.Training.prepare(first, device),
                            temporal.Training.prepare(second, device))
    source = spr.read_events(directory / "sprsound", "train")
    if (len(np.unique(cycles.patients)), len(train), len(first.labels), first.labels.sum(),
            len(second.labels), second.labels.sum()) != (77, 526, 4025, 786, 16582, 2834):
        raise ValueError("Expected the original training supplements")
    if (source.recordings, len(np.unique(source.rec)), len(np.unique(source.patients)),
            len(source.y), source.y.sum()) != (1949, 1772, 243, 6656, 482):
        raise ValueError("Expected the complete SPRSound 2022 training cohort")
    return supplement, source, timing.sprsound(source)


def scores(network, images):
    frames = temporal.predict(network, images.pixels)
    return confirmation.event_scores(frames, images.valid)
