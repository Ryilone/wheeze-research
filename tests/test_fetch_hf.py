import hashlib
import sys
import unittest
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from wheeze import fetch_hf as hf

VOLUMES = (b"first volume", b"second volume")
ARCHIVE = b"".join(VOLUMES)
FILES = {
    "steth_b.wav": b"wave b",
    "steth_b_label.txt": b"label b",
    "steth_a.wav": b"wave a",
    "steth_a_label.txt": b"label a",
}
# SHA-256 of the four sha256sum lines in basename order.
MANIFEST = "750b337a47438e34d4b11625ad0fb71b9d7f636d998df3119fed2a539b06c96f"


def write_pairs(directory):
    directory.mkdir()
    for name, data in FILES.items():
        (directory / name).write_bytes(data)


class FetchHFTests(unittest.TestCase):
    def setUp(self):
        self.data = Path(self.enterContext(TemporaryDirectory()))
        self.root = self.data / "hf-lung"
        self.root.mkdir()
        self.train = self.root / "train"
        self.archive = self.root / "train.7z"
        parts = tuple(
            hf.Source(part.name, part.url, hashlib.sha256(data).hexdigest())
            for part, data in zip(hf.PARTS, VOLUMES)
        )
        self.enterContext(
            patch.multiple(
                hf,
                PARTS=parts,
                TRAIN_SHA256=hashlib.sha256(ARCHIVE).hexdigest(),
                STETH_COUNT=2,
                STETH_SHA256=MANIFEST,
            )
        )
        self.enterContext(patch("builtins.print"))
        self.urlopen = self.enterContext(patch("wheeze.fetch.urlopen", side_effect=[]))
        self.which = self.enterContext(patch("shutil.which", return_value="bsdtar"))
        self.extract = self.enterContext(patch("subprocess.run", side_effect=self.unpack))

    def unpack(self, command, *, check):
        program, option, archive, flag, work, *patterns = command
        self.assertTrue(check)
        self.assertEqual((program, option, flag), ("bsdtar", "-xf", "-C"))
        self.assertEqual(patterns, ["train/steth_*.wav", "train/steth_*_label.txt"])
        self.assertEqual(archive.read_bytes(), ARCHIVE)
        write_pairs(work / "train")

    def test_truncated_download_keeps_only_verified_parts_and_retries_missing_part(self):
        self.urlopen.side_effect = [BytesIO(VOLUMES[0]), BytesIO(VOLUMES[1][:3])]
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch for train.7z.002"):
            hf.fetch(self.data)
        self.assertEqual(list(self.root.iterdir()), [self.root / "train.7z.001"])
        self.extract.assert_not_called()

        self.urlopen.reset_mock()
        response = BytesIO(VOLUMES[1])
        response.headers = {"Content-Type": "text/plain"}
        self.urlopen.side_effect = [response]
        with patch.object(sys, "argv", ["fetch_hf", "--data-dir", str(self.data)]):
            hf.main()
        self.urlopen.assert_called_once_with(hf.PARTS[1].url, timeout=90)
        self.extract.assert_called_once()
        self.assertEqual({p.name: p.read_bytes() for p in self.train.iterdir()}, FILES)
        self.assertFalse(self.archive.exists())

    def test_invalid_cached_inputs_are_preserved(self):
        for path in (self.root / "train.7z.001", self.archive):
            with self.subTest(path=path):
                path.write_bytes(b"user data")
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    hf.fetch(self.data)
                self.assertEqual(path.read_bytes(), b"user data")
        self.urlopen.assert_not_called()
        self.extract.assert_not_called()

    def test_file_created_during_download_is_preserved(self):
        target = self.root / "train.7z.001"

        def concurrent_write(url, timeout):
            target.write_bytes(b"user data")
            return BytesIO(VOLUMES[0])

        self.urlopen.side_effect = concurrent_write
        with self.assertRaises(FileExistsError):
            hf.fetch(self.data)
        self.assertEqual(target.read_bytes(), b"user data")
        self.assertEqual(list(self.root.iterdir()), [target])

    def test_joined_digest_checked_before_extraction(self):
        self.urlopen.side_effect = [BytesIO(data) for data in VOLUMES]
        with patch.object(hf, "TRAIN_SHA256", "0" * 64), self.assertRaisesRegex(
            ValueError, "SHA-256 mismatch for train.7z"
        ):
            hf.fetch(self.data)
        self.extract.assert_not_called()
        self.assertFalse(self.train.exists())

    def test_symlinks_cannot_substitute_for_cached_volumes_or_extracted_pairs(self):
        target = self.data / "other"
        write_pairs(target)
        (self.root / hf.PARTS[0].name).symlink_to(target / "steth_a.wav")
        with self.assertRaisesRegex(ValueError, "regular file"):
            hf.fetch(self.data)
        self.train.symlink_to(target, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "training directory"):
            hf.fetch(self.data)
        self.urlopen.assert_not_called()
        self.extract.assert_not_called()

    def test_failed_manifest_is_never_published_and_archive_can_be_reused(self):
        self.archive.write_bytes(ARCHIVE)
        with patch.object(hf, "STETH_SHA256", "0" * 64), self.assertRaisesRegex(
            ValueError, "manifest"
        ):
            hf.fetch(self.data)
        self.assertEqual(list(self.root.iterdir()), [self.archive])
        hf.fetch(self.data)
        expected = (self.train / "steth_a.wav", self.train / "steth_b.wav")
        self.assertEqual(hf.verify_steth(self.train), expected)
        self.urlopen.assert_not_called()

    def test_manual_extract_and_offline_rerun(self):
        self.archive.write_bytes(ARCHIVE)
        self.which.return_value = None
        with self.assertRaisesRegex(OSError, "rerun to verify"):
            hf.fetch(self.data)
        write_pairs(self.train)
        (self.train / "other_sensor.wav").write_bytes(b"unrelated")
        hf.fetch(self.data)
        self.which.assert_called_once_with("bsdtar")
        self.extract.assert_not_called()
        self.urlopen.assert_not_called()

    def test_existing_files_are_reverified_and_never_overwritten(self):
        write_pairs(self.train)
        for name in ("steth_a.wav", "steth_a_label.txt"):
            with self.subTest(name=name):
                path = self.train / name
                path.write_bytes(b"modified")
                with self.assertRaisesRegex(ValueError, "manifest"):
                    hf.fetch(self.data)
                self.assertEqual(path.read_bytes(), b"modified")
                path.write_bytes(FILES[name])
        (self.train / "steth_a.wav").rename(self.train / "steth_c.wav")
        with self.assertRaisesRegex(ValueError, "manifest"):
            hf.fetch(self.data)
        (self.train / "steth_a_label.txt").unlink()
        with self.assertRaisesRegex(ValueError, "pairs"):
            hf.fetch(self.data)
        self.urlopen.assert_not_called()
        self.extract.assert_not_called()

    def test_cli_default_and_error(self):
        with (
            patch.object(sys, "argv", ["fetch_hf"]),
            patch.object(sys, "stderr", new=StringIO()) as err,
            patch.object(hf, "fetch", side_effect=OSError("interrupted")) as fetch,
            self.assertRaises(SystemExit) as exit_context,
        ):
            hf.main()
        fetch.assert_called_once_with(Path("data"))
        self.assertEqual(exit_context.exception.code, 1)
        self.assertIn("interrupted", err.getvalue())
