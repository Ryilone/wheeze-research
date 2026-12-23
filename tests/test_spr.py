"""Offline SPRSound checks with synthetic files and a miniature source tree."""

import json
import sys
import unittest
import wave
from hashlib import sha1, sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
from scipy.signal import resample_poly

from wheeze import fetch_spr as source, spr
from wheeze.context import grouping


def wav(offset=0, rate=8000):
    stream = BytesIO()
    with wave.open(stream, "wb") as out:
        out.setparams((1, 2, rate, 0, "NONE", ""))
        out.writeframes((np.arange(800, dtype="<i2") + offset).tobytes())
    data = stream.getvalue()
    return data[:32] + b"\x04\x00" + data[34:]  # Reproduce the training block alignment.


def annotation(*events):
    return json.dumps({"event_annotation": [
        {"start": a, "end": b, "type": kind} for a, b, kind in events
    ]}).encode()


def pair(split, subject, number, *, empty=False):
    base = "BioCAS2022/train2022" if split == "train" else "BioCAS2022/test2022"
    folder = f"{base}_json" + ("" if split == "train" else f"/{split}_test_json")
    stem = f"{subject:08d}_1_0_p1_{number}"
    labels = annotation((75, 100, "Normal"), ("25.0", 75.0, "Wheeze+Crackle"))
    return {f"{base}_wav/{stem}.wav": wav(number),
            f"{folder}/{stem}.json": annotation() if empty else labels}


def entries(files):
    return [{"type": "blob", "mode": "100644", "path": path, "size": len(data),
             "sha": sha1(f"blob {len(data)}\0".encode() + data).hexdigest()}
            for path, data in files.items()]


def selection(files):
    lines = [f"{r['path']}\t{r['size']}\t{r['sha']}\n" for r in entries(files)]
    return sha256("".join(sorted(lines)).encode()).hexdigest()


def content(files):
    lines = [f"{path}:{sha256(data).hexdigest()}\n" for path, data in sorted(files.items())]
    return sha256("".join(lines).encode()).hexdigest()


class CohortTests(unittest.TestCase):
    def setUp(self):
        self.data = Path(self.enterContext(TemporaryDirectory()))
        self.root = self.data / "sprsound"
        self.train = (pair("train", 11, 2) | pair("train", 2, 3, empty=True)
                      | pair("train", 1, 1))
        self.inter = pair("inter", 3, 5) | pair("inter", 3, 4)
        self.files = self.train | self.inter
        self.tree = {
            "sha": source.COMMIT, "truncated": False,
            "tree": entries(self.files | pair("intra", 1, 6) | {"BioCAS2023/other.wav": b"x"}),
        }
        self.enterContext(patch.dict(source.SELECTION_SHA256,
                                     train=selection(self.train), inter=selection(self.inter)))
        self.enterContext(patch.dict(source.CONTENT_SHA256,
                                     train=content(self.train), inter=content(self.inter)))
        self.enterContext(patch("builtins.print"))
        self.network = self.enterContext(patch.object(source, "HTTPSConnection"))
        self.get = self.enterContext(patch.object(source, "_get", side_effect=self.download))
        self.requests = []

    def download(self, conn, target, limit, *, exact=False):
        if target == source.TREE:
            return json.dumps(self.tree).encode()
        prefix = f"/{source.REPO}/{source.COMMIT}/"
        self.assertTrue(target.startswith(prefix) and exact)
        path = target.removeprefix(prefix)
        self.requests.append(path)
        self.assertEqual(limit, len(self.files[path]))
        return self.files[path]

    def test_cli_selects_one_cohort_and_read_preserves_grouping(self):
        args = ["fetch_spr", "--data-dir", str(self.data)]
        with patch.object(sys, "argv", args):
            source.main()
        self.assertCountEqual(self.requests, self.train)
        self.requests.clear()
        with patch.object(sys, "argv", [*args, "--inter"]):
            source.main()
        self.assertCountEqual(self.requests, self.inter)
        self.network.reset_mock()
        source.fetch(self.data)
        train = spr.read_events(self.root, "train")
        inter = spr.read_events(self.root, "inter")
        self.network.assert_not_called()
        self.assertEqual(train.recordings, 3)
        self.assertEqual(train.content_sha256, content(self.train))
        np.testing.assert_array_equal(train.held, [False, False, True, True])
        self.assertIsNone(inter.held)
        self.assertEqual(inter.patients.min(), 3)
        self.assertEqual(inter.rec.min(), 3)
        cycles = inter.as_cycles()
        np.testing.assert_array_equal(cycles.y, [1, 0, 1, 0])
        np.testing.assert_array_equal(cycles.crackles, [1, 0, 1, 0])
        np.testing.assert_array_equal(cycles.bounds[:2], [[0.025, 0.075], [0.075, 0.1]])
        self.assertEqual(len(set(cycles.patients)), 1)
        sessions, aligned = grouping(cycles.stems, cycles.bounds)
        self.assertEqual((len(set(sessions)), len(set(aligned))), (2, 4))

    def test_unpinned_or_forbidden_splits_stop_before_io(self):
        source.CONTENT_SHA256["inter"] = None
        for split in ("intra", "inter", "2023", ""):
            for action, directory in ((spr.read_events, self.root), (source.fetch, self.data)):
                with self.assertRaises(ValueError):
                    action(directory, split)
        self.network.assert_not_called()
        self.assertFalse(self.root.exists())

    def test_inter_only_needs_train_metadata_and_uses_only_event_targets(self):
        kinds = ["Normal", "Wheeze", "Rhonchi", "Stridor", "Coarse Crackle",
                 "Fine Crackle", "Wheeze+Crackle"]
        labels = json.loads(annotation(*[(10 * i, 10 * i + 10, k) for i, k in enumerate(kinds)]))
        labels["record_annotation"] = "Normal"
        files = pair("inter", 3, 4)
        files[next(name for name in files if name.endswith(".json"))] = json.dumps(labels).encode()
        self.files = files  # Training payloads are deliberately unavailable.
        self.tree["tree"] = entries(self.train | files | pair("intra", 1, 6))
        source.SELECTION_SHA256["inter"] = selection(files)
        source.CONTENT_SHA256["inter"] = content(files)
        source.fetch(self.data, "inter")
        cycles = spr.read_events(self.root, "inter").as_cycles()
        np.testing.assert_array_equal(cycles.y, [0, 1, 0, 0, 0, 0, 1])
        np.testing.assert_array_equal(cycles.crackles, [0, 0, 0, 0, 1, 1, 1])

    def test_tree_and_both_selections_checked_even_for_train_only(self):
        for key, value in (("truncated", True), ("sha", "main"), ("tree", [])):
            with patch.dict(self.tree, {key: value}), self.assertRaises(ValueError):
                source.fetch(self.data)
        source.SELECTION_SHA256["inter"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "file list"):
            source.fetch(self.data)
        self.assertFalse(self.root.exists())
        self.assertEqual(self.requests, [])

    def test_overlap_and_ambiguous_membership_rejected_even_with_matching_pins(self):
        for files, error in ((pair("inter", 1, 4), "patient"), (pair("inter", 3, 1), "WAV")):
            source.SELECTION_SHA256["inter"] = selection(files)
            self.tree["tree"] = entries(self.train | files)
            with self.assertRaisesRegex(ValueError, error):
                source.fetch(self.data)
        self.tree["tree"] = entries(self.train | self.inter | pair("intra", 3, 4))
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            source.fetch(self.data)
        self.assertEqual(self.requests, [])

    def test_resume_only_missing_objects_and_never_replace_damaged_files(self):
        self.get.side_effect = [json.dumps(self.tree).encode(), wav(1), OSError("interrupted")]
        with self.assertRaisesRegex(OSError, "interrupted"):
            source.fetch(self.data)
        first = next((self.root / "raw").rglob("*.wav"))
        self.network.reset_mock()
        with self.assertRaises(FileNotFoundError):
            spr.read_events(self.root, "train")
        self.network.assert_not_called()
        self.get.side_effect = self.download
        source.fetch(self.data)
        self.assertEqual(len(self.requests), len(self.train) - 1)
        first.write_bytes(wav(7))
        for action, directory in ((spr.read_events, self.root), (source.fetch, self.data)):
            with self.assertRaisesRegex(ValueError, "blob mismatch"):
                action(directory, "train")
        self.assertTrue(first.read_bytes() == wav(7))

    def test_wrong_download_and_wrong_cohort_digest_rejected(self):
        self.get.side_effect = [json.dumps(self.tree).encode(), wav(9)]
        with self.assertRaisesRegex(ValueError, "blob mismatch"):
            source.fetch(self.data)
        self.assertFalse((self.root / "raw").exists())
        self.get.side_effect = self.download
        source.CONTENT_SHA256["train"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "content SHA-256"):
            source.fetch(self.data)
        with (patch.object(spr, "_recording") as decode,
              self.assertRaisesRegex(ValueError, "content SHA-256")):
            spr.read_events(self.root, "train")
        decode.assert_not_called()

    def test_cache_changed_between_verification_and_decode(self):
        source.fetch(self.data)
        verified = source.verify_cohort(self.root, "train")
        (self.root / "raw" / verified.rows[0].annotation.path).write_bytes(b"{}")
        with (patch.object(spr, "verify_cohort", return_value=verified),
              self.assertRaisesRegex(ValueError, "blob mismatch")):
            spr.read_events(self.root, "train")

    def test_concurrent_file_preserved_and_error_does_not_expose_its_name(self):
        def create_file(conn, target, limit, *, exact=False):
            data = self.download(conn, target, limit, exact=exact)
            if exact:
                path = self.root / "raw" / self.requests[-1]
                path.parent.mkdir(parents=True)
                path.write_bytes(b"existing")
            return data

        self.get.side_effect = create_file
        with self.assertRaises(FileExistsError) as error:
            source.fetch(self.data)
        path = self.root / "raw" / self.requests[-1]
        self.assertEqual(path.read_bytes(), b"existing")
        self.assertNotIn(path.name, str(error.exception))

    def test_symlinks_rejected_on_fetch_and_read(self):
        self.root.symlink_to(self.data, target_is_directory=True)
        with self.assertRaises(ValueError):
            source.fetch(self.data)
        self.network.assert_not_called()
        self.root.unlink()
        self.root.mkdir()
        (self.root / "tree.json").write_text(json.dumps(self.tree))
        (self.root / "raw").symlink_to(self.data, target_is_directory=True)
        for action, directory in ((spr.read_events, self.root), (source.fetch, self.data)):
            with self.assertRaisesRegex(ValueError, "symlink"):
                action(directory, "train")
        self.network.assert_not_called()

    def test_symlink_added_during_request_is_not_followed(self):
        def redirect(conn, target, limit, *, exact=False):
            if exact:
                (self.root / "raw").symlink_to(self.data, target_is_directory=True)
            return self.download(conn, target, limit, exact=exact)

        self.get.side_effect = redirect
        with self.assertRaisesRegex(ValueError, "symlink"):
            source.fetch(self.data)
        self.assertFalse((self.data / "BioCAS2022").exists())


class EventTests(unittest.TestCase):
    def test_whole_file_resampling_and_event_order(self):
        info = annotation((75, 100, "Rhonchi"), (25, 75, "Wheeze"))
        rows = list(spr._recording(wav(), info))
        signal = resample_poly(np.arange(800, dtype=float) / 32768, 1, 2).astype(np.float32)
        self.assertEqual([row[2] for row in rows], ["Wheeze", "Rhonchi"])
        self.assertTrue(np.array_equal(rows[0][3], signal[100:300]))
        self.assertTrue(np.array_equal(rows[1][3], signal[300:400]))
        self.assertEqual(list(spr._recording(wav(), annotation())), [])

    def test_invalid_event_bounds_labels_and_audio_rejected(self):
        for info in (b"{}", annotation((0, 1, "Other")), annotation((0, 101, "Normal")),
                     annotation((1, 1, "Normal")), annotation((True, 1, "Normal")),
                     annotation((0.1, 1, "Normal")), annotation((-1, 10, "Normal")),
                     annotation((0, 10, "Normal"), (9, 20, "Wheeze"))):
            with self.assertRaises(ValueError):
                list(spr._recording(wav(), info))
        for data in (b"", wav()[:-2], wav(rate=4000)):
            with self.assertRaises(ValueError):
                list(spr._recording(data, annotation((0, 10, "Normal"))))


class RequestTests(unittest.TestCase):
    def test_transient_requests_retry_but_redirects_and_oversized_bodies_fail(self):
        def response(code, body):
            result = BytesIO(body)
            result.status = code
            result.getheader = lambda name: "3"
            return result

        conn = Mock()
        conn.getresponse.side_effect = [
            response(429, b""), response(200, b"a"), response(200, b"ab"),
            response(302, b""), response(200, b"abc"),
        ]
        with patch.object(source.time, "sleep") as sleep:
            self.assertEqual(source._get(conn, "/", 2, exact=True), b"ab")
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [3, 2])
        for _ in range(2):
            with self.assertRaises(ValueError):
                source._get(conn, "/", 2)


if __name__ == "__main__":
    unittest.main()
