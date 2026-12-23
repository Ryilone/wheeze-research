"""Synthetic, in-memory tests for the later SPRSound event releases."""

from contextlib import redirect_stdout
from dataclasses import dataclass, fields
from hashlib import sha256
from io import BytesIO, StringIO
import json
from types import SimpleNamespace
import unittest
from unittest import mock
import wave

import numpy as np

from replication import acquire, releases
from wheeze import spr


def pcm(seed, count=8000):
    return np.random.default_rng(seed).integers(-9000, 9000, count).astype("<i2")


def wav(samples):
    out = BytesIO()
    with wave.open(out, "wb") as sink:
        sink.setnchannels(1)
        sink.setsampwidth(2)
        sink.setframerate(8000)
        sink.writeframes(samples.tobytes())
    return out.getvalue()


def event(start, end, kind="Normal"):
    return {"start": start, "end": end, "type": kind}


def note(*events, **extra):
    return json.dumps({"event_annotation": list(events), **extra}).encode()


@dataclass
class FakeBlob:
    path: str
    data: bytes

    @property
    def size(self):
        return len(self.data)

    def read(self, directory, retrieve=None):
        return retrieve(self) if retrieve else self.data


def pair(name, samples, annotation, patient="10000001"):
    return SimpleNamespace(patient=patient, wav=FakeBlob(f"w/{name}.wav", wav(samples)),
                           annotation=FakeBlob(f"j/{name}.json", annotation))


def load(*rows, seen=None):
    return releases.load(None, rows, set() if seen is None else seen)


class ReleaseTests(unittest.TestCase):
    def assert_signals(self, actual, expected):
        self.assertEqual([(s.dtype, s.tobytes()) for s in actual],
                         [(s.dtype, s.tobytes()) for s in expected])

    def test_reversed_events_empty_files_and_label_join(self):
        first, last = pcm(1), pcm(3)
        rows = [pair("a", first, note(event(500, 900, "Rhonchi"), event(100, 400, "Wheeze"))),
                pair("b", pcm(2), note(), "10000002"),
                pair("c", last, note(event(0, 250, "Wheeze+Crackle")), "10000003")]
        batch = load(*rows)
        self.assert_signals(batch.inputs.signals, [
            spr.resample(first).astype(np.float32)[400:1600],
            spr.resample(first).astype(np.float32)[2000:3600],
            spr.resample(last).astype(np.float32)[:1000]])
        self.assertEqual(batch.inputs.recordings.tolist(), [0, 0, 2])
        self.assertEqual(batch.patients.tolist(), [10000001, 10000001, 10000003])
        kinds, y = releases.outcomes(None, rows)
        self.assertEqual(kinds.tolist(), ["Wheeze", "Rhonchi", "Wheeze+Crackle"])
        self.assertEqual(y.tolist(), [1, 0, 1])
        self.assertEqual(batch.audit, {
            "recordings": 3, "patients": 3, "recordings_with_events": 2,
            "patients_with_events": 2, "events": 3,
            "events_overlapping_an_earlier_event": 0, "ends_clipped_by_at_most_one_ms": 0})

    def test_slices_match_the_2022_baseline(self):
        samples = pcm(4, 8003)
        annotation = note(event(333, 901, "Stridor"), event(7, 333, "Wheeze"))
        row = pair("a", samples, annotation)
        baseline = list(spr._recording(wav(samples), annotation))
        self.assert_signals(load(row).inputs.signals, [item[3] for item in baseline])
        self.assertEqual(releases.bounds(annotation), [item[:2] for item in baseline])
        self.assertEqual(releases.outcomes(None, [row])[0].tolist(), [i[2] for i in baseline])

    def test_inputs_are_blind_to_every_label(self):
        self.assertEqual([f.name for f in fields(releases.Inputs)], ["signals", "recordings"])
        spans = [(200, 600), (100, 500), (100, 500)]
        reference = load(pair("a", pcm(5), note(*(event(*s) for s in spans))))
        for kinds in (["Wheeze", "Normal", "Stridor"], ["Unseen", None, 7]):
            batch = load(pair("a", pcm(5), note(*(event(*s, k) for s, k in zip(spans, kinds)),
                                                record_annotation="CAS")))
            self.assert_signals(batch.inputs.signals, reference.inputs.signals)
            self.assertEqual(batch.audit, reference.audit)
        untyped = [{"start": a, "end": b} for a, b in spans]
        self.assert_signals(load(pair("a", pcm(5), note(*untyped))).inputs.signals,
                            reference.inputs.signals)

    def test_outcomes_ignore_the_record_label_and_keep_tied_order(self):
        events = [event(100, 500, "Wheeze"), event(100, 500, "Normal"), event(0, 50, "Stridor")]
        for extra in ({}, {"record_annotation": "Normal"}, {"record_annotation": "CAS"}):
            kinds, y = releases.outcomes(None, [pair("a", pcm(6), note(*events, **extra))])
            self.assertEqual(kinds.tolist(), ["Stridor", "Wheeze", "Normal"])
            self.assertEqual(y.tolist(), [0, 1, 0])

    def test_unknown_event_category(self):
        for kind in ("wheeze", "CAS", None, ["Wheeze"]):
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "Unknown event"):
                releases.outcomes(None, [pair("a", pcm(7), note(event(0, 100, kind)))])

    def test_overlaps_are_kept_and_counted_within_each_recording(self):
        # The third event overlaps the first, not the second. Touching is not overlap.
        spans = [(0, 900), (100, 200), (300, 400), (900, 1000)]
        batch = load(pair("a", pcm(8), note(*(event(*s) for s in spans))),
                     pair("b", pcm(9), note(event(0, 100))))
        self.assertEqual([len(s) for s in batch.inputs.signals], [3600, 400, 400, 400, 400])
        self.assertEqual(batch.audit["events_overlapping_an_earlier_event"], 2)

    def test_right_edge_clipping(self):
        for count, length in ((800, 40), (803, 42), (807, 44)):
            with self.subTest(count=count):
                batch = load(pair("a", pcm(10, count), note(event(0, 90), event(90, 101))))
                self.assertEqual(len(batch.inputs.signals[1]), length)
                self.assertEqual(batch.audit["ends_clipped_by_at_most_one_ms"], 1)
        exact = load(pair("a", pcm(10, 800), note(event(90, 100))))
        self.assertEqual(exact.audit["ends_clipped_by_at_most_one_ms"], 0)
        for span in ((90, 102), (100, 101), (200, 300)):
            with self.subTest(span=span), self.assertRaisesRegex(ValueError, "outside"):
                load(pair("a", pcm(10, 800), note(event(*span))))

    def test_malformed_spans_and_annotations(self):
        for span in ((5, 5), (9, 5), (-1, 5), (0, 1.5), (None, 5), (0, True), ("x", 5),
                     (0, float("nan")), (0, 10**9)):
            with self.subTest(span=span), self.assertRaises(ValueError):
                releases.bounds(note(event(*span)))
        for data in (b"[]", b"{}", b'{"event_annotation": {}}', b'{"event_annotation": [1]}',
                     b'{"event_annotation": [{"end": 5}]}', b"not json"):
            with self.subTest(data=data), self.assertRaises(ValueError):
                releases.bounds(data)
        self.assertEqual(releases.bounds(note(event("10", 20.0))), [(10, 20)])

    def test_repeated_waves(self):
        labelled, empty = note(event(0, 100)), note()
        old = pair("old", pcm(11), empty)
        seen = releases.prior_waves(None, [SimpleNamespace(rows=[old])])
        self.assertEqual(seen, {releases.pcm_digest(pcm(11))})
        before = set(seen)
        fresh = pair("a", pcm(12), labelled)
        for repeat in (pair("b", pcm(11), labelled), pair("b", pcm(11), empty),
                       pair("b", pcm(12), empty)):
            with self.assertRaisesRegex(ValueError, "Repeated"):
                load(fresh, repeat, seen=seen)
            self.assertEqual(seen, before)  # A failed release leaves the shared set alone.
        load(fresh, pair("c", pcm(13), empty), seen=seen)
        self.assertEqual(seen, before | {releases.pcm_digest(pcm(s)) for s in (12, 13)})
        with self.assertRaisesRegex(ValueError, "Repeated"):
            load(pair("later", pcm(13), labelled), seen=seen)

    def test_release_without_events(self):
        seen = set()
        with self.assertRaisesRegex(ValueError, "No events"):
            load(pair("a", pcm(14), note()), seen=seen)
        self.assertEqual(seen, set())

    def test_catalog_alone_decides_which_rows_are_dropped(self):
        # Shared patients are not filtered here. The given rows are used as they are.
        rows = [pair(str(s), pcm(s), note(event(0, 100)), "10000001") for s in (15, 16, 17)]
        batch = load(*rows)
        self.assertEqual(batch.inputs.recordings.tolist(), [0, 1, 2])
        self.assertEqual((batch.audit["recordings"], batch.audit["patients"]), (3, 1))


class FakeServer:
    """Stands in for HTTPSConnection, so the real bounded _get runs without a network."""

    def __init__(self, files, status=200):
        self.files, self.status = files, status
        self.connections, self.requests = [], []

    def __call__(self, host, timeout):
        conn = mock.MagicMock(host=host)

        def request(method, target, headers):
            self.requests.append(target)
            response = conn.getresponse.return_value.__enter__.return_value
            response.status = self.status
            response.read.side_effect = lambda limit: self.files[target][:limit]

        conn.request.side_effect = request
        conn.getresponse.return_value.__exit__.return_value = False
        self.connections.append(conn)
        return conn


class AcquireTests(unittest.TestCase):
    def setUp(self):
        self.groups = {year: tuple(pair(f"{year}_{i}", pcm(year + i, 80), note(event(0, i + 1)))
                                   for i in range(count))
                       for year, count in ((2023, 5), (2024, 1))}
        prefix = f"/{acquire.source.REPO}/{acquire.source.COMMIT}/"
        self.files = {prefix + b.path: b.data for rows in self.groups.values()
                      for r in rows for b in (r.wav, r.annotation)}
        self.expected = {
            str(year): sha256("".join(sorted(
                f"{b.path}:{sha256(b.data).hexdigest()}\n"
                for r in rows for b in (r.wav, r.annotation))).encode()).hexdigest()
            for year, rows in self.groups.items()}

    def verify(self, server, groups=None, **kwargs):
        with (mock.patch.object(acquire, "HTTPSConnection", server),
              mock.patch.object(acquire.source, "_cached",
                                return_value=groups or self.groups) as cached,
              redirect_stdout(StringIO())):
            result = acquire.verify("unused", **kwargs)
        # The catalog must come from the existing cache, even when downloading.
        cached.assert_called_once_with("unused", "tree.json", acquire.source.TREE_LIMIT,
                                       acquire.catalog, None)
        return result

    def test_offline_never_connects(self):
        server = mock.Mock(side_effect=AssertionError("network"))
        with mock.patch.object(acquire.source, "_get", server):
            groups, digests = self.verify(server)
        server.assert_not_called()
        self.assertIs(groups, self.groups)
        self.assertEqual(digests, self.expected)

    def test_download_has_the_same_digests_and_closes_connections(self):
        server = FakeServer(self.files)
        _, digests = self.verify(server, download=True)
        self.assertEqual(digests, self.expected)
        # Each listed file is requested once, and nothing else.
        self.assertEqual(sorted(server.requests), sorted(self.files))
        self.assertEqual(len(server.connections), 4)  # Three workers, then one for one pair.
        for conn in server.connections:
            self.assertEqual(conn.host, "raw.githubusercontent.com")
            conn.close.assert_called_once_with()

    def test_digests_do_not_depend_on_row_order_but_do_on_content(self):
        flipped = {year: rows[::-1] for year, rows in self.groups.items()}
        self.assertEqual(self.verify(None, flipped)[1], self.expected)
        self.groups[2024][0].annotation.data += b" "
        changed = self.verify(None)[1]
        self.assertEqual(changed["2023"], self.expected["2023"])
        self.assertNotEqual(changed["2024"], self.expected["2024"])

    def test_failed_download_closes_every_connection(self):
        server = FakeServer(self.files, status=404)
        with self.assertRaisesRegex(ValueError, "Unexpected HTTP 404"):
            self.verify(server, download=True)
        self.assertTrue(server.connections)
        for conn in server.connections:
            conn.close.assert_called_once_with()

    def test_cached_files_need_no_connection_when_downloading(self):
        server = mock.Mock(side_effect=AssertionError("network"))
        with mock.patch.object(FakeBlob, "read", lambda self, directory, retrieve=None: self.data):
            self.assertEqual(self.verify(server, download=True)[1], self.expected)
        server.assert_not_called()


if __name__ == "__main__":
    unittest.main()
