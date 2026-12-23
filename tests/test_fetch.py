import hashlib
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from wheeze.fetch import Source

PAYLOAD = b"offline-fixture"
DIGEST = hashlib.sha256(PAYLOAD).hexdigest()


class FetchTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("builtins.print"))
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.source = Source("sample.bin", "https://example.invalid/sample.bin", DIGEST)
        self.path = self.dir / self.source.name

    def test_existing_input_checksum_is_verified(self):
        self.path.write_bytes(PAYLOAD)
        with patch("wheeze.fetch.urlopen") as urlopen:
            self.source.download(self.dir)
            urlopen.assert_not_called()
        self.path.write_bytes(b"tampered")
        with patch("wheeze.fetch.urlopen") as urlopen, self.assertRaises(ValueError):
            self.source.download(self.dir)
        urlopen.assert_not_called()
        self.assertEqual(self.path.read_bytes(), b"tampered")

    def test_invalid_download_is_cleaned_up(self):
        with patch("wheeze.fetch.urlopen", return_value=BytesIO(b"bad")):
            with self.assertRaises(ValueError):
                self.source.download(self.dir)
        self.assertFalse(self.path.exists())
        self.assertEqual(list(self.dir.iterdir()), [])

    def test_successful_mocked_download(self):
        with patch("wheeze.fetch.urlopen", return_value=BytesIO(PAYLOAD)) as urlopen:
            self.source.download(self.dir)
            urlopen.assert_called_once_with(self.source.url, timeout=90)
        self.assertEqual(self.path.read_bytes(), PAYLOAD)
        self.assertEqual(list(self.dir.iterdir()), [self.path])

    def test_cache_on_filesystem_without_hardlinks(self):
        with (patch.object(Path, "hardlink_to", side_effect=OSError("unsupported")),
              patch("wheeze.fetch.urlopen", return_value=BytesIO(PAYLOAD))):
            self.source.download(self.dir)
        self.assertEqual(self.path.read_bytes(), PAYLOAD)
        self.assertEqual(list(self.dir.iterdir()), [self.path])

    def test_failed_copy_removes_only_the_partial_file(self):
        with (patch.object(Path, "hardlink_to", side_effect=OSError("unsupported")),
              patch("wheeze.fetch.urlopen", return_value=BytesIO(PAYLOAD)),
              patch("shutil.copyfileobj", side_effect=OSError("full disk")),
              self.assertRaisesRegex(OSError, "full disk")):
            self.source.download(self.dir)
        self.assertEqual(list(self.dir.iterdir()), [])

    def test_file_created_during_download_survives_fallback(self):
        def concurrent_write(*args, **kwargs):
            self.path.write_bytes(b"other file")
            return BytesIO(PAYLOAD)

        with (patch.object(Path, "hardlink_to", side_effect=OSError("unsupported")),
              patch("wheeze.fetch.urlopen", side_effect=concurrent_write),
              self.assertRaises(FileExistsError)):
            self.source.download(self.dir)
        self.assertEqual(self.path.read_bytes(), b"other file")
