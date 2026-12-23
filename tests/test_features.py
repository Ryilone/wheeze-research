import unittest
import wave
from io import BytesIO

import numpy as np

from wheeze.data import RATE, read_audio
from wheeze.features import WINDOW, features


def pcm_wav(frames, rate=RATE, width=2, channels=1):
    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(width)
        wav.setframerate(rate)
        wav.writeframes(frames)
    return buffer.getvalue()


class FeatureTests(unittest.TestCase):
    def test_gain_invariance(self):
        noise = np.random.default_rng(42).normal(size=RATE)
        original = features(noise)
        quiet = features(noise * 0.01)
        self.assertEqual(original.keys(), quiet.keys())
        for key in original:
            self.assertAlmostEqual(original[key], quiet[key], places=6, msg=key)

    def test_silence_is_finite(self):
        for length in (WINDOW, RATE):
            with self.subTest(length=length):
                result = features(np.zeros(length))
                self.assertTrue(result)
                self.assertTrue(np.isfinite(list(result.values())).all())

    def test_sustained_tone_has_stronger_ridge_than_broadband_noise(self):
        tone = features(np.sin(2 * np.pi * 500 * np.arange(RATE) / RATE))
        noise = features(np.random.default_rng(7).normal(size=RATE))
        self.assertGreater(tone["ridge_400_mean"], noise["ridge_400_mean"])
        self.assertGreater(tone["energy_400_mean"], tone["energy_800_mean"])


class ReadAudioTests(unittest.TestCase):
    def test_signed_pcm_scaling(self):
        for width in (2, 3, 4):
            with self.subTest(width=width):
                half = 1 << (8 * width - 2)
                frames = b"".join(v.to_bytes(width, "little", signed=True)
                                  for v in (-half, 0, half))
                samples = read_audio(pcm_wav(frames, width=width))
                np.testing.assert_allclose(samples, [-0.5, 0, 0.5])

    def test_resampling_preserves_tone_and_duration(self):
        rate = 44100
        tone = np.sin(2 * np.pi * 500 * np.arange(rate) / rate)
        samples = read_audio(pcm_wav((16384 * tone).astype("<i2").tobytes(), rate))
        self.assertEqual(samples.shape, (RATE,))
        expected = 0.5 * np.sin(2 * np.pi * 500 * np.arange(RATE) / RATE)
        np.testing.assert_allclose(samples[20:-20], expected[20:-20], atol=0.01)

    def test_rejects_low_rate_stereo_and_unsigned_pcm(self):
        for options in ({"rate": RATE // 2}, {"channels": 2}, {"width": 1}):
            with self.subTest(**options), self.assertRaises(ValueError):
                read_audio(pcm_wav(bytes(64), **options))
