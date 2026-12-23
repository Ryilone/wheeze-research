"""Exercise the optimizer and inference API on small random feature tensors."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from wheeze import confirmation, confirm_validation, detector, event_images, joint, temporal, timing


class CPUChecks(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.rng = np.random.default_rng(231)

    def test_real_event_optimizer_and_repeatability(self):
        n, k = 4, event_images.CELLS
        # Keep the real time axis and a reduced frequency dimension for speed.
        def fake(weak=False):
            img = self.rng.integers(-30, 30, size=(n, 6, 16, k * 4), dtype=np.int8)
            edges = np.tile(np.arange(k + 1).clip(4, k - 4) - 4, (n, 1))
            labels = np.array([0, 1, 0, 1], dtype=np.int8)
            dense = np.full((n, 4, k), -1, dtype=np.float32)
            if not weak:
                dense[:, 0, :] = 0
                dense[1::2, 0, 10:14] = 1
            return timing.Targets(event_images.Images(img, edges), labels, dense)

        ic, hf, spr, held = fake(), fake(), fake(True), fake(True)
        batch = [temporal.Training.prepare(x, "cpu") for x in (ic, hf, spr)]
        def one_pass():
            with patch.object(temporal, "EPOCHS", 1), patch.object(temporal, "BINS", 16):
                snapshots = temporal.fit(*batch)
            self.assertEqual(len(snapshots), 1)
            self.assertFalse(snapshots[0].training)
            self.assertEqual(next(snapshots[0].parameters()).device.type, "cpu")
            return temporal.predict(snapshots, held.images.pixels)

        frames = one_pass()
        np.testing.assert_array_equal(one_pass(), frames)
        self.assertEqual(frames.shape, (n, 4, k))
        self.assertTrue(np.isfinite(frames).all())
        for scorer in (temporal.scores, confirmation.event_scores):
            values = scorer(frames, held.images.valid)
            self.assertEqual(values.shape, (n,))
            self.assertTrue(np.isfinite(values).all())

    def test_joint_fit_and_components(self):
        def inputs(n):
            return detector.Inputs(self.rng.standard_normal((n, 54)), {
                name: list(self.rng.standard_normal((n, 3, 16, 16)).astype(np.float16))
                for name in detector.VIEWS
            })
        fitting, held = inputs(10), inputs(3)
        extra = joint.Supplement(torch.ones((4, 3, 16, 16), dtype=torch.float16),
                                 np.array([0, 0, 1, 1]), {})
        model = joint.fit(fitting, np.arange(10) % 2, extra, "cpu")
        parts = model.components(held)
        self.assertEqual(set(parts), {"periodicity", "joint", *detector.VIEWS})
        for a in parts.values():
            self.assertEqual(a.shape, (3,))
            self.assertTrue(np.isfinite(a).all())

    def test_tied_event_thresholds_match_exhaustive_search(self):
        for _ in range(100):
            n, m = map(int, self.rng.integers([2, 1], [35, 6]))
            y = self.rng.integers(0, 2, n)
            y[:2] = [0, 1]
            scores = self.rng.integers(-5, 6, size=(m, n))
            f1, clean = [], []
            for threshold in np.unique(scores):
                pred = scores >= threshold
                tp = pred[:, y == 1].sum(axis=1)
                fp = pred[:, y == 0].sum(axis=1)
                f1.append(((2 * tp / (y.sum() + tp + fp)).min(), threshold))
                if (tp > 0).all() and not fp.any():
                    clean.append((tp.min(), threshold))
            actual = confirm_validation.event_thresholds(y, dict(enumerate(scores)))
            self.assertEqual(actual["primary"], max(f1)[1])
            self.assertEqual(actual["strict"], max(clean)[1] if clean else None)
