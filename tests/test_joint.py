"""Offline checks for auxiliary preparation and joint training."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from wheeze import auxiliary, detector, joint, network, spectrogram


def source():
    samples = np.random.default_rng(7).integers(
        -1000, 1000, (3, auxiliary.SAMPLES), dtype=np.int16
    )
    events = np.zeros((3, auxiliary.FRAMES, len(auxiliary.EVENTS)), dtype=np.uint8)
    wheeze = auxiliary.EVENTS.index("Wheeze")
    events[:2, :, wheeze] = 1
    events[2, -1, wheeze] = 1  # Only the final window is ambiguous, in any permutation.
    return auxiliary.StethoscopeData(
        samples, events, np.array(["20000101", "20000102", "20000101"]),
        np.array([False, True, False]),
    )


class JointTests(unittest.TestCase):
    def test_prepare_uses_only_fitting_pcm_and_reports_skipped_windows(self):
        data = source()
        with patch.object(spectrogram, "compressed", wraps=spectrogram.compressed) as transform:
            extra = joint.prepare(data)
        pcm = np.concatenate([call.args[0] for call in transform.call_args_list])
        expected = data.samples[~data.development].ravel()[:len(pcm)]
        np.testing.assert_array_equal(pcm, expected.astype(np.float32) / 32768)
        n = len(auxiliary.WINDOW_LENGTHS)
        np.testing.assert_array_equal(extra.labels, [1] * n + [0] * (n - 1))
        self.assertEqual(extra.summary, {
            "fit_recordings": 2, "fit_date_groups": 1,
            "reserved_recordings": 1, "reserved_date_groups": 1,
            "training_windows": 2 * n - 1, "positive_windows": n,
            "ambiguous_fit_windows_skipped": 1,
        })
        self.assertEqual(extra.images.device.type, "cpu")
        self.assertEqual(extra.images.dtype, torch.float16)
        shape = (2 * n - 1, 3, spectrogram.BINS, spectrogram.PADDED_STEPS)
        self.assertEqual(extra.images.shape, shape)
        first = spectrogram.compressed(transform.call_args_list[0].args[0])
        np.testing.assert_array_equal(extra.images[0].numpy(), first)
        data.samples[data.development] = -32768
        data.events[data.development] = 0
        again = joint.prepare(data)
        np.testing.assert_array_equal(again.images.numpy(), extra.images.numpy())
        np.testing.assert_array_equal(again.labels, extra.labels)
        self.assertEqual(again.summary, extra.summary)

    def test_rejects_empty_single_class_or_overlapping_fit_dates(self):
        data = source()
        data.development[:] = True
        with self.assertRaises(ValueError):
            joint.prepare(data)
        data = source()
        data.events[~data.development] = 0  # Only the reserved row has positives.
        with self.assertRaises(ValueError):
            joint.prepare(data)
        data = source()
        data.dates[:] = data.dates[0]
        with self.assertRaises(ValueError):
            joint.prepare(data)

    def test_fit_and_predict_use_compressed_half_precision_cpu_inputs(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        images = np.random.default_rng(9).normal(size=(9, 3, 16, 24)).astype(np.float16)
        train = detector.Inputs(np.zeros((4, 1)), {"compressed": list(images[:4])})
        labels = np.array([0, 1, 1, 0])
        extra = joint.Supplement(torch.from_numpy(images[4:7]), np.array([1, 0, 1]), {})
        with (
            patch.object(detector, "fit") as original,
            patch.object(network, "BATCH", 4),
            patch.object(network, "fit", wraps=network.fit) as transfer,
        ):
            model = joint.fit(train, labels, extra, "cpu")
        original.assert_called_once_with(train, labels, "cpu")
        transfer.assert_called_once()
        x, y, recipe = transfer.call_args.args
        torch.testing.assert_close(x, train.tensor("compressed", "cpu"))
        np.testing.assert_array_equal(y, labels)
        self.assertEqual(recipe, network.RECIPES["compressed"])
        aux_x, aux_y = transfer.call_args.kwargs["supplement"]
        torch.testing.assert_close(aux_x, extra.images)
        np.testing.assert_array_equal(aux_y, extra.labels)

        probe = detector.Inputs(np.zeros((2, 1)), {"compressed": list(images[7:])})
        original.return_value.device = "cpu"
        base = {"periodicity": [3, -2], "contrast": [1, 2], "compressed": [-3, 4]}
        original.return_value.components.return_value = base.copy()
        scores = model.components(probe)
        original.return_value.components.assert_called_once_with(probe)
        for name, values in base.items():
            np.testing.assert_array_equal(scores[name], values)
        expected = network.predict(model.snapshots, probe.tensor("compressed", "cpu"))
        self.assertTrue(np.isfinite(expected).all())
        np.testing.assert_array_equal(scores["joint"], expected)
