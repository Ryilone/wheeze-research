import unittest

import numpy as np
from scipy.special import expit, logit

from wheeze.context import session_scores


class ContextTests(unittest.TestCase):
    def test_unrelated_people_sessions_modes_and_devices_are_invariant(self):
        others = ["102_1b1_Pr_mc_A", "101_1b2_Pr_mc_A",
                  "101_1b1_Pr_sc_A", "101_1b1_Pr_mc_B"]
        stems = ["101_1b1_Pr_mc_A"] + others
        scores = np.array([0.4, 2.0, -5.0, 7.0, 2.0])
        np.testing.assert_allclose(
            session_scores(scores, stems, [(0, 1)] * len(scores)), scores
        )

    def test_only_exact_multichannel_boundaries_share_the_maximum(self):
        for mode in ("mc", "sc"):
            stems = [f"101_1b1_{loc}_{mode}_A" for loc in ("Ar", "Al")]
            scores = np.array([-1.0, 3.0])
            synced = session_scores(scores, stems, [(0, 1), (0, 1)])
            later = session_scores(scores, stems, [(0, 1), (0, 1.01)])
            expected = 0.1 * (scores.max() - scores[0]) if mode == "mc" else 0
            self.assertAlmostEqual(synced[0] - later[0], expected)

    def test_pooling_is_permutation_equivariant(self):
        scores = np.array([-1.2, 0.5, 2.1])
        stems = np.array(["101_1b1_Al_mc_A", "101_1b1_Al_mc_A", "101_1b1_Ar_mc_A"])
        times = np.array([(0, 1), (1, 2), (0, 1)])
        expected = session_scores(scores, stems, times)
        order = np.array([2, 0, 1])
        np.testing.assert_allclose(
            session_scores(scores[order], stems[order], times[order]), expected[order]
        )
        pool = logit(expit(scores - 0.8).mean()) + 0.8
        self.assertAlmostEqual(expected[0],
                               0.45 * scores[0] + 0.15 * scores[:2].mean()
                               + 0.30 * pool + 0.10 * scores[2])

    def test_peer_adjustment_excludes_the_current_cycle(self):
        scores = np.array([7.0, 2.0])
        stems = ["101_1b1_Al_sc_A"] * 2
        result = session_scores(scores, stems, [(0, 1), (1, 2)])
        pooled = logit(expit(scores - 0.8).mean()) + 0.8
        # The only other cycle has exactly neutral support, expit(2 - 2).
        expected = 0.55 * scores[0] + 0.15 * scores.mean() + 0.30 * pooled
        self.assertAlmostEqual(result[0], expected)

    def test_two_channels_of_one_breath_are_not_repeated_breaths(self):
        stems = ["101_1b1_Al_mc_A", "101_1b1_Ar_mc_A"]
        scores = [4.0, 4.0]
        same = session_scores(scores, stems, [(1, 2), (1, 2)])
        other = session_scores(scores, stems, [(1, 2), (2, 3)])
        np.testing.assert_allclose(same, scores)
        self.assertTrue(np.all(other > same))

    def test_bad_inputs_raise(self):
        with self.assertRaises(ValueError):
            session_scores([0], [], [])
        with self.assertRaises(ValueError):
            session_scores([np.nan], ["101_1b1_Pr_mc_A"], [(0, 1)])
