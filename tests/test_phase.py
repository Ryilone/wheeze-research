"""Numerical controls for acoustic confirmation on synthetic signals."""

import unittest

import numpy as np
from scipy.signal import chirp

from wheeze.data import RATE
from wheeze.phase import STABLE_PHASE, _steady_bins, _track, measure


class PhaseTests(unittest.TestCase):
    def setUp(self):
        t = np.arange(3 * RATE) / RATE
        self.rng = np.random.default_rng(71)
        burst = np.exp(-((t - 0.7) / 0.23) ** 2)
        self.tone = chirp(t, 300, 3, 387) * burst
        self.harmonic = chirp(t, 600, 3, 774, phi=15) * burst
        self.stems = ["1_1_L_mc_A", "1_1_R_mc_A"]
        self.times = [(0, 3), (0, 3)]

    def noisy(self, signal):
        return signal + self.rng.normal(size=len(signal)) * 0.02

    def test_same_tone_across_microphones_and_overtone(self):
        waves = [self.noisy(self.tone + 0.3 * self.harmonic) for _ in range(2)]
        scores = measure(waves, self.stems, self.times)
        shifted = measure(waves, self.stems, self.times, control=True)
        for name in ("simultaneous", "harmonic"):
            self.assertTrue((getattr(scores, name) > 0.9).all())
            self.assertTrue((getattr(shifted, name) < 0.15).all())
        self.assertEqual(scores.simultaneous[0], scores.simultaneous[1])
        np.testing.assert_array_equal(
            scores.strength(), np.maximum(scores.harmonic, scores.simultaneous)
        )

    def test_single_sensor_can_supply_its_own_harmonic(self):
        pair = self.noisy(self.tone + self.harmonic)
        solo = self.noisy(self.tone)
        result = measure([pair, solo], ["1_1_L_sc_A", "1_1_R_sc_A"], self.times)
        np.testing.assert_array_equal(result.simultaneous, [0, 0])
        self.assertGreater(result.harmonic[0], 0.9)
        self.assertLess(result.harmonic[1], 0.2)

    def test_fixed_pitch_and_its_octave_cannot_confirm_themselves(self):
        t = np.arange(3 * RATE) / RATE
        phase = 2 * np.pi * 317 * t
        tone = (np.sin(phase) + 0.45 * np.cos(2 * phase)) * np.exp(-((t - 1.2) / 0.5) ** 4)
        result = measure([self.noisy(tone), self.noisy(tone)], self.stems, self.times)
        self.assertTrue((result.strength() < 0.2).all())

    def test_steady_mask_covers_only_full_windows_and_one_neighbor(self):
        for start in (0, 1, 5):
            z = np.zeros((21, 6), complex)
            z[start:start + 16, 2] = np.exp(0.35j * np.arange(16))
            expected = np.zeros(z.shape, bool)
            expected[start:start + 16, 1:4] = True
            np.testing.assert_array_equal(_steady_bins(z), expected)
            np.testing.assert_array_equal(_steady_bins(z[start:start + 16]), expected[start:start + 16])
            self.assertFalse(_steady_bins(z[start:start + 15]).any())

    def test_steady_mask_matches_direct_phase_comparisons(self):
        # Vary pitch jitter around the cutoff and include both frequency edges.
        z = np.exp(1j * self.rng.normal(size=(45, 8)) * np.linspace(0.03, 0.36, 8))
        expected = np.zeros(z.shape, bool)
        for i in range(len(z) - 15):
            for k in range(z.shape[1]):
                phase = np.angle(z[i:i + 16, k])
                if abs(np.mean(np.exp(1j * (phase[4:] - phase[:-4])))) >= STABLE_PHASE:
                    expected[i:i + 16, max(k - 1, 0):k + 2] = True
        self.assertTrue(expected.any() and not expected.all())
        np.testing.assert_array_equal(_steady_bins(z), expected)

    def test_quiet_phase_vectors_keep_their_direction_and_silence_stays_zero(self):
        z = np.zeros((16, 5), dtype=np.complex64)
        angles = np.zeros(16)
        for i in range(12):
            angles[i + 4] = angles[i] + (-1) ** i * np.arccos(0.9701)
        for amplitude in (1.0, 1e-4, 1e-8, 1e-39):
            z[:, 0] = amplitude * np.exp(1j * angles)
            with np.errstate(invalid="raise", over="raise", divide="raise"):
                result = _steady_bins(z)
            self.assertTrue(result[:, :2].all())
            self.assertFalse(result[:, 2:].any())

    def test_duplicate_microphone_retains_only_its_own_harmonic(self):
        wave = self.noisy(self.tone + self.harmonic)
        result = measure([wave, -wave * 2], self.stems, self.times)
        np.testing.assert_array_equal(result.simultaneous, [0, 0])
        self.assertTrue((result.harmonic > 0.9).all())

    def test_silence_cannot_disguise_a_copied_tone(self):
        t = np.arange(3 * RATE) / RATE
        burst = chirp(t, 240, 3, 395) * ((t > 0.7) & (t < 1.6))
        distinct = measure([burst, self.noisy(burst)], self.stems, self.times)
        self.assertTrue((distinct.simultaneous > 0.9).all())
        for gain in (1, -2, 0.25):
            for noise in (0, 0.0001):
                other = gain * burst + noise * self.rng.standard_normal(len(t))
                for shift in (False, True, "frequency"):
                    scores = measure([burst, other], self.stems, self.times, control=shift)
                    np.testing.assert_array_equal(scores.simultaneous, [0, 0])

    def test_frequency_control_breaks_an_exact_octave_and_match(self):
        waves = [self.noisy(self.tone + self.harmonic) for _ in range(2)]
        result = measure(waves, self.stems, self.times, control="frequency")
        self.assertTrue((result.strength() < 0.2).all())
        with self.assertRaises(ValueError):
            measure(waves, self.stems, self.times, control="other")

    def test_different_people_sessions_devices_or_intervals_cannot_pair(self):
        x = self.noisy(self.tone)
        for second, times in [
            ("2_1_R_mc_A", self.times), ("1_2_R_mc_A", self.times),
            ("1_1_R_mc_B", self.times), ("1_1_R_sc_A", self.times),
            ("1_1_R_mc_A", [(0, 3), (0.01, 3.01)]),
        ]:
            with self.subTest(second=second, times=times):
                result = measure([x, x], [self.stems[0], second], times)
                np.testing.assert_array_equal(result.simultaneous, [0, 0])

    def test_order_and_gain_invariance(self):
        waves = [self.noisy(self.tone + self.harmonic), self.noisy(self.tone)]
        for control in (False, True):
            a = measure(waves, self.stems, self.times, control=control)
            b = measure([waves[1] * 2, waves[0] / 4], self.stems[::-1],
                        self.times, control=control)
            for name in ("simultaneous", "harmonic"):
                np.testing.assert_allclose(getattr(a, name), getattr(b, name)[::-1], atol=1e-6)

    def test_silence_short_signal_and_bad_inputs(self):
        for length in (1, RATE * 3):
            waves = [np.zeros(length), np.zeros(length)]
            result = measure(waves, self.stems, self.times)
            np.testing.assert_array_equal(result.strength(), [0, 0])
        for waves in ([], [[], []], [[np.nan], [0]], [[0], self.tone]):
            with self.assertRaises(ValueError):
                measure(waves, self.stems, self.times)
        with self.assertRaises(ValueError):
            measure([self.tone, self.tone], [self.stems[0]] * 2, self.times)

    def test_path_can_drift_one_bin_per_step_but_cannot_jump(self):
        self.assertEqual(_track(np.eye(8), 8).item(), 1)
        self.assertEqual(_track(np.eye(7), 8).size, 0)
        self.assertEqual(_track(np.eye(8)[::2], 4).item(), 0.25)
        # A path can begin in the middle of a longer cycle.
        scores = _track(np.pad(np.eye(8), ((5, 3), (0, 0))), 8)
        self.assertEqual(scores.argmax(), 5)
        self.assertEqual(scores.max(), 1)

    def test_confirmation_follows_time_cells_without_using_padding(self):
        waves = [self.noisy(self.tone + self.harmonic), self.noisy(self.tone)]
        edges = np.tile([0, 0, RATE // 3, RATE, 3 * RATE, 3 * RATE], (2, 1))
        result = measure(waves, self.stems, self.times, edges=edges)
        np.testing.assert_array_equal(result.by_cell.max(axis=1), result.strength())
        np.testing.assert_array_equal(result.by_cell.argmax(axis=1), [2, 2])
        self.assertFalse(result.by_cell[:, [0, -1]].any())
        with self.assertRaises(ValueError):
            measure(waves, self.stems, self.times, edges=edges[:, :-2])
