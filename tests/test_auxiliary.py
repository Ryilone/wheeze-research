"""Offline HF_Lung_V1 reader checks using synthetic WAV/label pairs."""

import unittest
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from wheeze.auxiliary import StethoscopeData, read_steth


class AuxiliaryTests(unittest.TestCase):
    def setUp(self):
        self.train = Path(self.enterContext(TemporaryDirectory()))

    def pair(
        self, labels="", stamp="200001011200", *, channels=1, width=2, rate=4000, frames=60000
    ):
        path = self.train / f"steth_{stamp}_A.wav"
        with wave.open(str(path), "wb") as stream:
            stream.setparams((channels, width, rate, 0, "NONE", "not compressed"))
            stream.writeframes(np.arange(frames * channels, dtype=f"<i{width}").tobytes())
        path.with_name(path.stem + "_label.txt").write_text(labels, encoding="utf-8-sig")
        return path

    def read(self, *paths):
        with patch("wheeze.auxiliary.verify_steth", return_value=paths) as verify:
            data = read_steth(self.train)
            verify.assert_called_once_with(self.train)
            return data

    def test_requires_verified_training_directory(self):
        self.pair()
        with self.assertRaisesRegex(ValueError, "pairs"):
            read_steth(self.train)

    def test_training_windows_use_every_sample_of_fitting_dates(self):
        fitting = self.pair("Wheeze 00:00:00 00:00:15")
        held = self.pair("", "200001020100")
        data = self.read(fitting, held)
        windows, labels = zip(*data.training_windows())
        self.assertEqual(sorted(map(len, windows)), [6000, 8000, 10000, 10000, 12000, 14000])
        self.assertEqual(labels, (1,) * 6)
        np.testing.assert_array_equal(np.concatenate(windows), data.samples[0])
        lengths = [len(x) for x, _ in data.training_windows()]
        self.assertEqual(lengths, list(map(len, windows)))

    def test_ambiguous_fragments_treated_only_as_missing_auxiliary_examples(self):
        data = self.read(self.pair("Wheeze 00:00:00 00:00:00.09"))
        self.assertEqual([y for _, y in data.training_windows()], [0] * 5)
        data.events[0, 9, 3] = 1
        self.assertEqual([y for _, y in data.training_windows()], [1] + [0] * 5)

    def test_pcm_and_event_columns_with_two_stage_rounding_and_clipping(self):
        path = self.pair(
            "I 00:00:-0.100 00:00:00.010\n\n"
            "E\t00:00:00.0051\t00:00:00.0149\n"
            "D 00:00:00.025 00:00:00.055\n"
            "Stridor 00:00:00.100 00:00:00.220\n"
            "Rhonchi 00:00:14.980 00:00:15.500\n"
            "Wheeze 00:00:-1.000 00:00:-0.100\n"
            "Wheeze 00:00:00.041 00:00:00.042\n"
            "Wheeze 00:00:14.900 00:00:15.200\n"
        )
        data = self.read(path)
        self.assertIsInstance(data, StethoscopeData)
        pcm = np.arange(60000, dtype=np.int16)
        np.testing.assert_array_equal(data.samples, pcm[None, :], strict=True)
        np.testing.assert_array_equal(data.windows, pcm.reshape(5, 12000), strict=True)
        self.assertTrue(np.shares_memory(data.windows, data.samples))
        expected = np.zeros((1, 1500, 6), dtype=np.uint8)
        expected[0, :1, 0] = 1
        expected[0, :2, 1] = 1  # 20.4 and 59.6 samples round to 20 and 60, then 0 and 2.
        expected[0, 2:6, 2] = 1
        expected[0, 1490:, 3] = 1
        expected[0, 1498:, 4] = 1
        expected[0, 10:22, 5] = 1
        np.testing.assert_array_equal(data.events, expected, strict=True)

    def test_window_threshold_overlap_and_grouped_split(self):
        # Unique wheeze frames per window: 9, 10, 1, 0, 200.
        labels = (
            "Wheeze 00:00:02.91 00:00:03.05\n"
            "Wheeze 00:00:02.92 00:00:03.02\n"
            "Wheeze 00:00:05.95 00:00:06.01\n"
            "Rhonchi 00:00:09.00 00:00:12.00\n"
            "Wheeze 00:00:12.00 00:00:14.00\n"
        )
        data = self.read(
            self.pair(labels), self.pair(labels, "200001020100"), self.pair("", "200001020200")
        )
        np.testing.assert_array_equal(data.dates, ["20000101", "20000102", "20000102"], strict=True)
        np.testing.assert_array_equal(data.development, [False, True, True], strict=True)
        self.assertFalse(data.events[2].any())
        y = np.array([0, 1, 0, 0, 1] * 2 + [0] * 5, dtype=np.int64)
        valid = [False, True, False, True, True]
        np.testing.assert_array_equal(data.labels, y, strict=True)
        np.testing.assert_array_equal(data.valid, valid * 2 + [True] * 5, strict=True)
        np.testing.assert_array_equal(data.fit_mask, valid + [False] * 10, strict=True)
        np.testing.assert_array_equal(
            data.development_mask, [False] * 5 + valid + [True] * 5, strict=True
        )

    def test_malformed_annotations_and_dates(self):
        for line in ("Other 00:00:0 00:00:1", "I 00:00:0", "D 00:01:0 00:00:2",
                     "E 00:00:1 00:00:0", "Wheeze 00:00:nan 00:00:2", "I 00:00:0 00:00:inf"):
            with self.subTest(line=line), self.assertRaises(ValueError):
                self.read(self.pair(line))
        for stamp in ("abc", "20000230", "200001"):
            with self.subTest(stamp=stamp), self.assertRaises(ValueError):
                self.read(self.pair(stamp=stamp))

    def test_unexpected_wav_format_and_truncated_data(self):
        for kwargs in (dict(channels=2), dict(width=1), dict(rate=8000), dict(frames=59999)):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                self.read(self.pair(**kwargs))
        path = self.pair()
        path.write_bytes(path.read_bytes()[:-2])
        with self.assertRaisesRegex(ValueError, "Truncated"):
            self.read(path)
        path.write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "Invalid"):
            self.read(path)
