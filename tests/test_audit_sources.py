"""Exercise both audit modes with synthetic in-memory inputs only."""

import hashlib
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch
from zipfile import ZipFile

import numpy as np
from scipy.io import wavfile

from examples import audit_sources
from wheeze.data import ROOT, read_audio
from wheeze.fetch import ARCHIVE, SPLIT, Source


def _wav(peak):
    pcm = np.zeros(4000, dtype="<i2")
    pcm[2000] = peak
    stream = BytesIO()
    wavfile.write(stream, 8000, pcm)
    return stream.getvalue()


def _row(patient, wav):
    # Match SPRSound's unusual four-byte block alignment for 16-bit mono.
    data = wav[:32] + b"\x04\x00" + wav[34:]
    return SimpleNamespace(patient=patient, wav=Mock(read=Mock(return_value=data)))


class SourceAuditTests(unittest.TestCase):
    def test_no_rounding_difference_for_the_same_waveform(self):
        samples = np.random.default_rng(0).integers(-8192, 8192, 4000, dtype=np.int16)
        samples[2000] = 30000
        out = BytesIO()
        wavfile.write(out, 8000, samples)
        wav = out.getvalue()
        ic = audit_sources._quantize(read_audio(wav))
        spr = audit_sources._spr_pcm(_row("00000001", wav).wav.read())
        np.testing.assert_array_equal(ic, spr)
        self.assertEqual(len(audit_sources._patches(ic) & audit_sources._patches(spr)), 1)

    def _check(self, include_test):
        a, b, silent = _wav(26000), _wav(-24000), _wav(0)
        stems = ["101_1b1_Ar_sc_A", "102_1b1_Ar_sc_B", "102_1b2_Ar_sc_B"]
        # The second row becomes test because patient 102 also has a test row.
        split = "\n".join(f"{s} {role}" for s, role in zip(stems, ("train", "train", "test")))
        buffer = BytesIO()
        with ZipFile(buffer, "w") as archive:
            for stem, wav in zip(stems, (a, b, silent)):
                archive.writestr(ROOT + stem + ".wav", wav)
                archive.writestr(ROOT + stem + ".txt", "must never be decoded")

        rows = {
            "train": [_row("00000001", a), _row("00000001", a), _row("00000011", b)],
            "inter": [_row("00000003", a)],
        }
        paths = {
            Path("steth_200001010100_A.wav"): np.pad(audit_sources._quantize(read_audio(a)), (13, 0)),
            Path("steth_200001020100_A.wav"): np.pad(audit_sources._quantize(read_audio(b)), (0, 7)),
        }
        directory = Path("synthetic")
        argv = ["audit_sources", "--data-dir", str(directory)]
        if include_test:
            argv.append("--include-test")
        output = StringIO()
        line = f"{hashlib.sha256(a).hexdigest()}  {stems[0]}.wav\n"
        digest = hashlib.sha256(line.encode()).hexdigest()
        with (
            patch("sys.argv", argv), redirect_stdout(output),
            patch.object(audit_sources, "TRAIN_WAV_SHA256", digest),
            patch.object(Source, "verify", autospec=True) as verify,
            patch.object(Path, "read_text", return_value=split),
            patch.object(Path, "open", return_value=buffer),
            patch.object(ZipFile, "open", autospec=True, side_effect=ZipFile.open) as opened,
            patch.object(audit_sources, "verify_cohort",
                         side_effect=lambda root, key: SimpleNamespace(rows=rows[key])) as spr,
            patch.object(audit_sources, "verify_steth", return_value=tuple(paths)) as hf,
            patch.object(audit_sources, "read_steth_pcm", side_effect=paths.__getitem__),
        ):
            audit_sources.main()

        sources = (SPLIT, ARCHIVE) if include_test else (SPLIT,)
        self.assertEqual(verify.call_args_list, [call(s, directory / s.name) for s in sources])
        self.assertEqual([c.args[1] for c in opened.call_args_list],
                         [ROOT + s + ".wav" for s in (stems if include_test else stems[:1])])
        splits = ("train", "inter") if include_test else ("train",)
        self.assertEqual(spr.call_args_list, [call(directory / "sprsound", s) for s in splits])
        self.assertEqual(rows["inter"][0].wav.read.call_count, int(include_test))
        hf.assert_called_once_with(directory / "hf-lung" / "train")

        # Each group has exactly one distinct patch, either the A or B impulse.
        kinds = dict(spr_train_fit="A", spr_train_dev="B", icbhi_train="A",
                     hf_train_fit="A", hf_train_dev="B")
        if include_test:
            kinds.update(icbhi_test="B", spr_inter="A")
        self.assertEqual(json.loads(output.getvalue()), {
            "icbhi_training_wav_sha256": digest,
            "shared_across_training_patients": {"icbhi": 0, "spr": 0},
            "groups": {g: {"recordings": 2 if g in ("spr_train_fit", "icbhi_test") else 1,
                           "recordings_with_patches": 2 if g == "spr_train_fit" else 1,
                           "unique_patches": 1} for g in kinds},
            "shared_hashes": {f"{x}_vs_{y}": int(kinds[x] == kinds[y])
                              for x, y in combinations(kinds, 2)},
        })

    def test_default_never_opens_held_out_members_or_verifies_entire_archive(self):
        self._check(False)

    def test_explicit_post_lock_flag_adds_both_groups(self):
        self._check(True)

    def test_abbreviated_test_flag_is_rejected_before_io(self):
        with (patch("sys.argv", ["audit_sources", "--include-t"]), redirect_stderr(StringIO()),
              patch.object(audit_sources, "audit") as audit, self.assertRaises(SystemExit) as exc):
            audit_sources.main()
        self.assertEqual(exc.exception.code, 2)
        audit.assert_not_called()

    def test_unpinned_inter_stops_before_archive_access_and_redacts_details(self):
        output, errors = StringIO(), StringIO()
        with (
            patch("sys.argv", ["audit_sources", "--include-test"]),
            redirect_stdout(output), redirect_stderr(errors),
            patch.object(Source, "verify", autospec=True) as verify,
            patch.object(Path, "read_text", return_value="synthetic split"),
            patch.object(Path, "open") as opened,
            patch.object(audit_sources, "verify_cohort", side_effect=[
                SimpleNamespace(rows=()), ValueError("private digest")
            ]),
            self.assertRaises(SystemExit) as exc,
        ):
            audit_sources.main()
        self.assertEqual(exc.exception.code, 1)
        verify.assert_called_once_with(SPLIT, Path("data") / SPLIT.name)
        opened.assert_not_called()
        self.assertEqual(output.getvalue(), "")
        self.assertNotIn("private digest", errors.getvalue())
