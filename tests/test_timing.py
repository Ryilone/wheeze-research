import unittest
from types import SimpleNamespace

import numpy as np
import torch

from wheeze import auxiliary, temporal, timing
from wheeze.data import RATE, CycleSet
from wheeze.event_images import CELLS, SHAPE
from wheeze.timing import HEADS


def spr_source():
    return SimpleNamespace(
        split="train", signals=[np.zeros(RATE), np.zeros(2 * RATE)],
        rec=np.array([0, 1]), patients=np.array([4, 5]),
        held=np.array([False, True]), y=np.array([0, 1]),
    )


class CycleTimingTests(unittest.TestCase):
    def setUp(self):
        # Two files from the same patient, with nonconsecutive rows for file A.
        self.cycles = CycleSet(
            signals=[np.zeros(RATE), np.zeros(RATE), np.zeros(5 * RATE)],
            stems=np.array(["A", "B", "A"]), bounds=np.array([[1, 2], [0, 1], [2, 7]]),
            patients=np.ones(3), devices=np.full(3, "mic"),
            y=np.array([1, 1, 0]), crackles=np.array([1, 0, 1]),
        )
        self.events = {
            "A": [(0.9, 1.2, "wheeze"), (1.1, 1.3, "wheeze"), (1.95, 2.03, "crackle"),
                  (6.99, 7.1, "crackle")],
            "B": [(0.1, 0.4, "wheeze")],
        }

    def test_overlap_is_counted_once_and_boundary_events_split_between_cycles(self):
        targets, summary = timing.icbhi(self.cycles, self.events)
        self.assertTrue(all(s["disagreements"] == 0 for s in summary.values()))
        widths = np.diff(targets.images.edges)
        counts = (targets.dense[:, :2] * widths[:, None]).sum(axis=2)
        expected = RATE * np.array([[0.3, 0.05], [0.3, 0], [0, 0.04]])
        np.testing.assert_allclose(counts, expected, atol=1e-4)
        # The long cycle contains 30 ms at its start and 10 ms at its end.
        np.testing.assert_allclose(targets.dense[2, 1, [0, -1]] * widths[2, [0, -1]],
                                   RATE * np.array([0.03, 0.01]))
        self.assertTrue((targets.dense[:, 2:] == -1).all())

    def test_disputes_mask_only_the_affected_recording_and_class(self):
        self.events["A"].append((3, 4, "wheeze"))
        self.events["B"].append((0.3, 0.4, "crackle"))
        targets, summary = timing.icbhi(self.cycles, self.events)
        np.testing.assert_array_equal(targets.labels, [1, 1, 0])
        np.testing.assert_array_equal((targets.dense[:, :2] == -1).all(axis=2),
                                      [[True, False], [False, True], [True, False]])
        self.assertTrue((targets.dense[[0, 1, 2], [1, 0, 1]].max(axis=1) > 0).all())
        self.assertEqual(summary["wheeze"], dict(disagreements=1, recordings_without_timing=1,
                                                 cycles_without_timing=2))
        self.assertEqual(summary["crackle"]["cycles_without_timing"], 1)

    def test_annotations_must_match_the_training_recordings(self):
        for events in ({"A": []}, {**self.events, "C": []}):
            with self.assertRaises(ValueError):
                timing.icbhi(self.cycles, events)


class AuxiliaryTimingTests(unittest.TestCase):
    def setUp(self):
        self.source = auxiliary.StethoscopeData(
            samples=np.zeros((2, auxiliary.SAMPLES), dtype=np.int16),
            events=np.zeros((2, auxiliary.FRAMES, len(auxiliary.EVENTS)), dtype=np.uint8),
            dates=np.array(["20000101", "20000102"]), development=np.array([False, True]),
        )

    def test_reserved_dates_are_separate_and_ambiguous_windows_are_omitted(self):
        events = self.source.events
        minimum = auxiliary.MIN_WHEEZE_FRAMES
        events[0, :minimum - 1, 3] = 1
        events[0, -minimum:, 3] = 1
        events[1, :, [1, 3, 4]] = 1  # Expiration, wheeze and rhonchi.
        train, held = timing.stethoscope(self.source)
        np.testing.assert_array_equal(train.labels, [0, 0, 0, 0, 1])
        np.testing.assert_array_equal(held.labels, np.ones(5))
        self.assertTrue((held.images.edges[:, -1] == 3 * RATE).all())
        self.assertTrue((held.dense[:, 1] == -1).all())
        for head in (0, 2, 3):
            np.testing.assert_array_equal(held.dense[:, head], held.images.valid)
        counts = (train.dense[:, 0] * np.diff(train.images.edges)).sum()
        self.assertAlmostEqual(counts, minimum * auxiliary.FRAME_SAMPLES, places=4)

    def test_rejects_shared_dates(self):
        self.source.dates[1] = self.source.dates[0]
        with self.assertRaisesRegex(ValueError, "date"):
            timing.stethoscope(self.source)

    def test_spr_has_only_segment_labels_and_requires_disjoint_training_patients(self):
        source = spr_source()
        targets = timing.sprsound(source)
        np.testing.assert_array_equal(targets.labels, source.y)
        self.assertTrue((targets.dense == -1).all())
        for change in (dict(split="inter"), dict(held=None), dict(patients=np.array([4, 4]))):
            with self.assertRaises(ValueError):
                timing.sprsound(SimpleNamespace(**(vars(source) | change)))


class TemporalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_training_keeps_validity_separate_from_unknown_times(self):
        targets = timing.sprsound(spr_source())
        train = temporal.Training.prepare(targets, "cpu")
        np.testing.assert_array_equal(train.tags[:, -1].numpy(), targets.images.valid)
        frames = torch.zeros_like(train.tags[:, :-1])
        weak, local = temporal._loss_terms(frames, train.tags, train.labels)
        self.assertTrue((weak > 0).all())
        self.assertTrue((local == 0).all())
        frames[:, 0] = 120 * (1 - train.tags[:, -1])
        padded, _ = temporal._loss_terms(frames, train.tags, train.labels)
        torch.testing.assert_close(padded, weak)
        frames[:, 0] += train.tags[:, -1]
        increased, _ = temporal._loss_terms(frames, train.tags, train.labels)
        self.assertGreater(increased[0], weak[0])
        self.assertLess(increased[1], weak[1])

    def test_training_rejects_single_class_or_misaligned_targets(self):
        targets = timing.sprsound(spr_source())
        with self.assertRaises(ValueError):
            temporal.Training.prepare(targets.take([0]), "cpu")
        targets.dense = targets.dense[:, :, :-1]
        with self.assertRaises(ValueError):
            temporal.Training.prepare(targets, "cpu")

    def test_local_gradients_exclude_unknown_times_and_padding(self):
        tags = torch.full((1, len(HEADS) + 1, CELLS), -1.0)
        tags[:, -1] = 0
        tags[:, -1, 1:4] = 1
        tags[0, 1, :3] = torch.tensor([1, 0, 1])
        frames = torch.zeros_like(tags[:, :-1], requires_grad=True)
        _, local = temporal._loss_terms(frames, tags, torch.zeros(1))
        local.sum().backward()
        self.assertEqual(frames.grad.count_nonzero().item(), 2)
        self.assertGreater(frames.grad[0, 1, 1].item(), 0)
        self.assertLess(frames.grad[0, 1, 2].item(), 0)

    def test_inference_reverses_the_time_axis_with_the_input(self):
        pixels = np.random.default_rng(15).integers(-80, 80, size=(2, *SHAPE), dtype=np.int8)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(13)
            model = temporal.EventNet().eval()
        frames = temporal.predict([model], pixels)
        self.assertEqual(frames.shape, (2, len(HEADS), CELLS))
        self.assertTrue(np.isfinite(frames).all())
        self.assertGreater(np.ptp(frames, axis=2).max(), 0)
        reversed_frames = temporal.predict([model], pixels[..., ::-1])
        np.testing.assert_allclose(reversed_frames, frames[..., ::-1], atol=1e-6)

    def test_scores_pool_only_valid_wheeze_logits_and_remain_finite(self):
        frames = np.full((2, len(HEADS), CELLS), 120.0)
        valid = np.zeros((2, CELLS), dtype=bool)
        valid[0, 1:3] = valid[1, -1] = True
        frames[0, 0, 1:3] = np.log([1, 3])
        frames[1, 0, -1] = 1000
        np.testing.assert_allclose(temporal.scores(frames, valid), [np.log(2), 1000])

    def test_scores_reject_nonfinite_misaligned_and_fully_masked_rows(self):
        frames = np.zeros((2, len(HEADS), CELLS))
        valid = np.ones((2, CELLS), dtype=bool)
        for values, mask in [(frames[:, :-1], valid), (frames, valid[:, :-1]),
                             (frames, valid & [[True], [False]]), (frames + np.nan, valid)]:
            with self.assertRaises(ValueError):
                temporal.scores(values, mask)
