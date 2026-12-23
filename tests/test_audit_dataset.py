"""Check the optional post-evaluation audit with synthetic PCM only."""

import unittest
from io import BytesIO
from zipfile import ZipFile

import numpy as np
from scipy.io import wavfile

from examples.audit_dataset import audit
from tests.test_data import SPLIT, STEMS, archive
from wheeze.data import ROOT


class DatasetAuditTests(unittest.TestCase):
    def test_counts_unique_shared_audio_and_applies_the_same_split(self):
        # All four synthetic WAVs have identical PCM and constant half-second cycles.
        with archive(STEMS) as source:
            result = audit(source, SPLIT)
        self.assertEqual(result["shared_patients"], 0)
        self.assertEqual(result["shared_pcm_payloads"], 1)
        self.assertEqual(result["shared_resampled_cycles"], 1)
        self.assertEqual(result["train"]["annotations"], {
            "neither": 1, "crackles_only": 1, "wheezes_only": 1, "both": 1,
        })
        meditron = result["test"]["by_device"]["Meditron"]
        self.assertEqual(meditron, {
            "patients": 1,
            "recording_formats": {"4000 Hz, 16 bit": 2},
            "negative_cycles": 4,
            "positive_cycles": 4,
            "median_cycle_seconds": 0.5,
        })

    def test_matching_segment_in_different_recordings(self):
        buffer = BytesIO()
        stems = ["101_1b1_Ar_sc_A", "102_1b1_Ar_sc_B"]
        with ZipFile(buffer, "w") as source:
            for index, stem in enumerate(stems):
                pcm = np.arange(4000, dtype=np.int16)
                pcm[2000:] += index
                data = BytesIO()
                wavfile.write(data, 4000, pcm)
                source.writestr(ROOT + stem + ".wav", data.getvalue())
                source.writestr(ROOT + stem + ".txt", "0 0.5 0 1\n0.5 1 1 1\n")
        with ZipFile(buffer) as source:
            report = audit(source, f"{stems[0]} train\n{stems[1]} test")
        self.assertEqual(report["shared_pcm_payloads"], 0)
        self.assertEqual(report["shared_resampled_cycles"], 1)
        self.assertEqual(report["test"]["by_device"]["B"]["negative_cycles"], 0)
