"""Exercise the optional cross-dataset audit using only synthetic, in-memory PCM."""

import hashlib
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from unittest.mock import call, patch
from zipfile import ZipFile

import numpy as np
from scipy.io import wavfile

from examples import audit_transfer
from wheeze.data import RATE, ROOT
from wheeze.fetch import ARCHIVE, SPLIT, Source


def _clip(peak):
    pcm = np.zeros(RATE // 2, dtype="<i2")
    pcm[RATE // 4] = peak
    return pcm


class TransferAuditTests(unittest.TestCase):
    def test_quantization_rounds_and_clips_resampling_overshoot(self):
        samples = np.array([-1.1, -1.6 / 32768, 0.4 / 32768, 0.6 / 32768, 1.1])
        pcm = audit_transfer._quantize(samples)
        self.assertEqual(pcm.dtype.str, "<i2")
        self.assertTrue(np.array_equal(pcm, [-32768, -2, 0, 1, 32767]))

    def test_short_constant_and_tied_peaks_are_skipped(self):
        tied = np.zeros(RATE, dtype=np.int16)
        tied[1500], tied[2000] = 30000, -30000
        for pcm in (_clip(-32768)[:-1], np.zeros(RATE), np.full(RATE, 77), tied):
            self.assertEqual(audit_transfer._patches(pcm), set())
        tied[2000], tied[2001] = 0, -30000
        self.assertEqual(len(audit_transfer._patches(tied)), 2)

    def test_patch_stays_exact_after_arbitrary_shift_and_repetition(self):
        pcm = _clip(-32768)
        pcm[0], pcm[-1] = 53, -53  # Tied at the join, so no extra peak there.
        expected = {hashlib.sha256(pcm.tobytes()).digest()}
        self.assertTrue(audit_transfer._patches(pcm) == expected)
        shifted = np.pad(np.tile(pcm, 2), (317, 21))
        self.assertTrue(audit_transfer._patches(shifted) == expected)
        pcm[-1] += 1
        self.assertTrue(expected.isdisjoint(audit_transfer._patches(pcm)))

    def test_verified_cli_uses_repaired_split_and_shifted_dates_without_labels(self):
        train = _clip(13000)
        reserved = _clip(-32768)
        files = {
            "101_1b1_Ar_sc_A": np.tile(train, 2),
            "102_1b1_Ar_sc_B": reserved,  # Moved to test with the same patient's other file.
            "102_1b2_Ar_sc_B": _clip(0),
        }
        split = "\n".join(f"{stem} {side}" for stem, side in zip(files, ("train", "train", "test")))
        buffer = BytesIO()
        with ZipFile(buffer, "w") as source:
            for stem, pcm in files.items():
                wav = BytesIO()
                wavfile.write(wav, RATE, pcm)
                source.writestr(ROOT + stem + ".wav", wav.getvalue())
                source.writestr(ROOT + stem + ".txt", "annotations deliberately unused")

        directory = Path("synthetic")
        paths = {
            Path("steth_200001010100_A.wav"): np.pad(train, (13, 0)),
            Path("steth_200001010200_A.wav"): np.pad(train, (0, 55)),
            Path("steth_200001020100_A.wav"): np.pad(reserved, (247, 12)),
        }
        output = StringIO()
        with (
            patch("sys.argv", ["audit_transfer", "--data-dir", str(directory)]),
            patch.object(Source, "verify", autospec=True) as verify,
            patch.object(Path, "read_text", return_value=split),
            patch.object(audit_transfer, "ZipFile", return_value=ZipFile(buffer)),
            patch.object(audit_transfer, "verify_steth", return_value=tuple(paths)) as steth,
            patch.object(audit_transfer, "read_steth_pcm", side_effect=paths.__getitem__),
            redirect_stdout(output),
        ):
            audit_transfer.main()
        self.assertEqual(verify.call_args_list, [
            call(SPLIT, directory / SPLIT.name), call(ARCHIVE, directory / ARCHIVE.name),
        ])
        steth.assert_called_once_with(directory / "hf-lung" / "train")
        self.assertEqual(json.loads(output.getvalue()), {
            "groups": {
                "icbhi_train": {"recordings": 1, "unique_patches": 1},
                "icbhi_test": {"recordings": 2, "unique_patches": 1},
                "hf_train": {"recordings": 2, "unique_patches": 1},
                "hf_date_reserved": {"recordings": 1, "unique_patches": 1},
            },
            "shared_hashes": {
                "icbhi_train_vs_icbhi_test": 0,
                "icbhi_train_vs_hf_train": 1,
                "icbhi_train_vs_hf_date_reserved": 0,
                "icbhi_test_vs_hf_train": 0,
                "icbhi_test_vs_hf_date_reserved": 1,
                "hf_train_vs_hf_date_reserved": 0,
            },
        })

    def test_failed_verification_stops_before_loading_and_redacts_details(self):
        output, errors = StringIO(), StringIO()
        with (
            patch("sys.argv", ["audit_transfer", "--data-dir", "synthetic"]),
            patch.object(Source, "verify", side_effect=ValueError("private digest")),
            patch.object(audit_transfer, "audit") as audit,
            redirect_stdout(output), redirect_stderr(errors), self.assertRaises(SystemExit) as exc,
        ):
            audit_transfer.main()
        self.assertEqual(exc.exception.code, 1)
        audit.assert_not_called()
        self.assertEqual(output.getvalue(), "")
        self.assertNotIn("private digest", errors.getvalue())
