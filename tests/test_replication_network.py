"""Tiny synthetic CPU checks; no recordings and no full-length training."""

import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from replication import network
from replication.acoustics import BINS, SCALE, STEPS

LABELS = np.array([0, 1, 2, 3, 0, 1, 2, 3, 0, 1])


def setUpModule():
    # One thread keeps float reductions repeatable. fit() also reseeds torch globally.
    unittest.addModuleCleanup(torch.set_num_threads, torch.get_num_threads())
    unittest.addModuleCleanup(torch.set_rng_state, torch.get_rng_state())
    torch.set_num_threads(1)


def images(count=len(LABELS), seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(-120, 121, (count, 5, BINS, STEPS), dtype=np.int8)


def tiny_fit(pixels, labels=LABELS, seed=7, epochs=3, keep=2):
    with patch.multiple(network, EPOCHS=epochs, KEEP=keep, BATCH=8):
        return network.fit(pixels, labels, torch.device("cpu"), seed)


class Ramp(nn.Module):
    """Direction-sensitive stand-in whose logits can be worked out by hand."""

    def __init__(self, gain):
        super().__init__()
        self.gain = nn.Parameter(torch.tensor(float(gain)))

    def forward(self, x):
        early = x[..., :STEPS // 2].mean((1, 2, 3))
        late = x[..., STEPS // 2:].mean((1, 2, 3))
        return self.gain * torch.stack([early, late, early - late, early + 3 * late], 1)


class FitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pixels = images()
        cls.snapshots = tiny_fit(cls.pixels)
        cls.logits = network.predict(cls.snapshots, cls.pixels)

    def test_snapshots_are_frozen_distinct_and_limited_to_the_last_epochs(self):
        self.assertEqual(len(self.snapshots), 2)
        for model in self.snapshots:
            self.assertFalse(any(m.training for m in model.modules()))
            self.assertFalse(any(p.requires_grad for p in model.parameters()))
        first, last = (m.classify.weight for m in self.snapshots)
        self.assertFalse(torch.equal(first, last))

    def test_same_seed_repeats_despite_global_rng_and_preserves_inputs(self):
        pixels, labels = self.pixels.copy(), LABELS.copy()
        torch.rand(13)
        again = tiny_fit(pixels, labels)
        for a, b in zip(self.snapshots, again, strict=True):
            for name, value in a.state_dict().items():
                self.assertTrue(torch.equal(value, b.state_dict()[name]), name)
        np.testing.assert_array_equal(pixels, self.pixels)
        np.testing.assert_array_equal(labels, LABELS)

    def test_seed_changes_the_fit(self):
        other = tiny_fit(self.pixels, seed=8, epochs=1, keep=1)[0]
        same = tiny_fit(self.pixels, seed=7, epochs=1, keep=1)[0]
        self.assertFalse(torch.equal(other.classify.weight, same.classify.weight))

    def test_epoch_covers_every_row_and_oversamples_rare_classes(self):
        # Each image is filled with its own row number, so batches reveal their rows.
        pixels = np.empty_like(self.pixels)
        pixels[:] = np.arange(len(LABELS), dtype=np.int8)[:, None, None, None]
        batches = []

        def record(x, rng):
            batches.append(np.rint(x[:, 0, 0, 0].numpy() * SCALE).astype(int))
            return x

        with patch.object(network, "_augment", record):
            tiny_fit(pixels, epochs=1, keep=1)
        self.assertEqual([len(b) for b in batches], [8 + 16, 2 + 16])
        np.testing.assert_array_equal(
            np.sort(np.concatenate([b[:-16] for b in batches])), np.arange(len(LABELS)))
        for batch in batches:
            np.testing.assert_array_equal(LABELS[batch[-16:]], [3] * 12 + [2] * 4)

    def test_predictions_are_finite_four_way_and_independent_of_batch(self):
        self.assertEqual(self.logits.shape, (len(LABELS), 4))
        self.assertTrue(np.isfinite(self.logits).all())
        alone = network.predict(self.snapshots, self.pixels[:1])
        np.testing.assert_allclose(alone, self.logits[:1], rtol=1e-4, atol=1e-5)

    def test_time_reversal_does_not_change_predictions(self):
        reverse = self.pixels[..., ::-1]
        np.testing.assert_allclose(
            network.predict(self.snapshots, reverse), self.logits, rtol=1e-5, atol=1e-6)
        # The network itself is directional, so the check above is not vacuous.
        with torch.inference_mode():
            x = torch.from_numpy(self.pixels.copy()).float() / SCALE
            one_way = self.snapshots[0](x) - self.snapshots[0](x.flip(-1))
        self.assertGreater(float(one_way.abs().max()), 1e-5)

    def test_rejects_bad_classes_and_images(self):
        pixels = self.pixels
        cases = {
            "missing class": (pixels, np.where(LABELS == 3, 0, LABELS)),
            "extra class": (pixels, np.r_[LABELS[:-1], 4]),
            "negative class": (pixels, np.r_[LABELS[:-1], -1]),
            "misaligned": (pixels[:-1], LABELS),
            "column labels": (pixels, LABELS[:, None]),
            "float images": (pixels.astype(np.float32), LABELS),
            "missing channel": (pixels[:, :4], LABELS),
            "swapped axes": (pixels.swapaxes(2, 3), LABELS),
            "empty": (pixels[:0], LABELS[:0]),
        }
        for name, (x, y) in cases.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, "Expected aligned"):
                tiny_fit(x, y)


class PredictTests(unittest.TestCase):
    def test_requires_snapshots_and_quantized_pixels(self):
        batch = images(3)
        for models, x in [([], batch), ([Ramp(1)], batch[:0]), ([Ramp(1)], batch / SCALE)]:
            with self.assertRaises(ValueError):
                network.predict(models, x)
        batch.setflags(write=False)
        self.assertEqual(network.predict([Ramp(1)], batch).shape, (3, 4))

    def test_averages_snapshots_and_directions_in_order_across_chunks(self):
        pixels = images(130, seed=3)  # Crosses the 128-row inference chunk.
        actual = network.predict([Ramp(1), Ramp(4)], pixels)
        # Mean gain is 2.5; both directions reduce each half to the full mean.
        mean = pixels.astype(float).mean((1, 2, 3)) / SCALE
        expected = 2.5 * mean[:, None] * np.array([1, 1, 0, 4])
        self.assertEqual(actual.shape, (130, 4))
        np.testing.assert_allclose(actual, expected, atol=1e-5)


class AugmentTests(unittest.TestCase):
    def test_keeps_shape_and_source_while_changing_values(self):
        source = torch.ones(2, 5, BINS, STEPS)
        torch.manual_seed(0)
        for seed in range(20):  # Reach the optional flip, shift and mask branches.
            result = network._augment(source, np.random.default_rng(seed))
            self.assertEqual(result.shape, source.shape)
            self.assertTrue(torch.isfinite(result).all())
            self.assertFalse(torch.equal(result, source))
        self.assertTrue(torch.equal(source, torch.ones_like(source)))


if __name__ == "__main__":
    unittest.main()
