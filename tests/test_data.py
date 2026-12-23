"""Tests for wheeze.data using small synthetic archives built in memory."""

import unittest
import wave
from io import BytesIO
from zipfile import ZipFile

import numpy as np
from scipy.io import wavfile

from wheeze.data import RATE, ROOT, Cycle, annotations, partition, read_audio, read_recording, split_audit

LABELS = "0.0 0.5 0 0\n0.5 1.0 1 0\n1.0 1.5 0 1\n1.5 2.0 1 1\n"


def wav():
    buffer = BytesIO()
    wavfile.write(buffer, 4000, np.ones(8000, dtype=np.int16))
    return buffer.getvalue()


def archive(stems, extra=(), labels=LABELS):
    buffer = BytesIO()
    with ZipFile(buffer, "w") as zf:
        for stem in stems:
            zf.writestr(ROOT + stem + ".wav", wav())
            zf.writestr(ROOT + stem + ".txt", labels)
        for name, data in extra:
            zf.writestr(name, data)
    return ZipFile(BytesIO(buffer.getvalue()))


# Invented 900-series IDs keep examples distinct from the study patients.
STEMS = ["901_1b1_Al_sc_Meditron", "901_1b1_Pr_sc_Meditron", "902_1b1_Ar_sc_Meditron",
         "903_2b2_Ar_mc_LittC2SE"]
SPLIT = "901_1b1_Al_sc_Meditron train\n901_1b1_Pr_sc_Meditron test\n" \
        "902_1b1_Ar_sc_Meditron train\n903_2b2_Ar_mc_LittC2SE test\n"


class AnnotationTests(unittest.TestCase):
    def test_four_label_combinations_including_both(self):
        flags = [(c.crackle, c.wheeze) for c in annotations(LABELS)]
        self.assertEqual(flags, [(0, 0), (1, 0), (0, 1), (1, 1)])
        self.assertEqual(annotations(LABELS)[0], Cycle(0.0, 0.5, 0, 0))

    def test_invalid_annotations_raise(self):
        for text in ["", "0 1 2 0", "1 1 0 0", "-1 1 0 0", "0 inf 0 0",
                     "0 1 0 0\n0.5 2 0 1", "0 1 0"]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                annotations(text)


class PartitionTests(unittest.TestCase):
    def test_split_audit_counts_moved_recordings_and_distinct_people(self):
        additional = "901_1b1_Ar_sc_Meditron"
        split = SPLIT + additional + " train\n"
        with archive([*STEMS, additional]) as zf:
            train, test = partition(zf, split)
            result = split_audit(zf, split, train, test)
        self.assertEqual(result["original_shared_patients"], 1)
        self.assertEqual(result["recordings_moved_to_test"], 2)
        self.assertEqual(result["final_shared_patients"], 0)
        # The synthetic fixture deliberately reuses a single waveform.
        self.assertEqual(result["shared_wav_size_crc32_pairs"], 1)
        self.assertEqual(result["train_recordings"], 1)
        self.assertEqual(result["test_recordings"], 4)

    def test_test_role_takes_precedence_for_shared_patient(self):
        train, test = partition(archive(STEMS), SPLIT)
        self.assertEqual(train, ["902_1b1_Ar_sc_Meditron"])
        self.assertEqual(test, ["901_1b1_Al_sc_Meditron", "901_1b1_Pr_sc_Meditron",
                                "903_2b2_Ar_mc_LittC2SE"])

    def test_lowercase_mirror_path_is_ignored(self):
        mirror = ROOT.replace("Respiratory_Sound_Database", "respiratory_sound_database", 1) + STEMS[0]
        zf = archive(STEMS, [(mirror + ".wav", wav()), (mirror + ".txt", LABELS)])
        train, test = partition(zf, SPLIT)
        self.assertEqual(len(train) + len(test), len(STEMS))

    def test_equipment_suffix_mismatch_is_tolerated(self):
        split = SPLIT.replace("LittC2SE", "Litt3200")
        self.assertIn("903_2b2_Ar_mc_LittC2SE", partition(archive(STEMS), split)[1])

    def test_invalid_inputs_raise(self):
        cases = {
            "unpaired": (archive(STEMS, [(ROOT + "904_1b1_Al_sc_Meditron.wav", wav())]), SPLIT),
            "bad role": (archive(STEMS), SPLIT.replace("train", "valid", 1)),
            "missing row": (archive(STEMS), SPLIT.rsplit("\n", 2)[0]),
            "different site": (archive(STEMS), SPLIT.replace("902_1b1_Ar", "902_1b1_Al")),
            "no train": (archive(STEMS), SPLIT.replace("train", "test")),
            "empty zip": (archive([]), ""),
        }
        for name, (zf, split) in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                partition(zf, split)


class CycleAudioTests(unittest.TestCase):
    def test_packed_24_bit_pcm_preserves_sign_and_scale(self):
        integers = [-(2**23), -1, 0, 1, 2**23 - 1]
        stream = BytesIO()
        with wave.open(stream, "wb") as recording:
            recording.setnchannels(1)
            recording.setsampwidth(3)
            recording.setframerate(RATE)
            recording.writeframes(b"".join(x.to_bytes(3, "little", signed=True) for x in integers))
        np.testing.assert_array_equal(read_audio(stream.getvalue()), np.array(integers) / 2**23)

    def test_resampling_preserves_in_band_tone_and_rejects_alias(self):
        # At 4 kHz a 3.6 kHz tone would alias to 400 Hz without anti-alias filtering.
        for rate in (10_000, 44_100):
            for tone in (400, 3600):
                with self.subTest(rate=rate, tone=tone):
                    t = np.arange(rate) / rate
                    pcm = np.rint(16384 * np.sin(2 * np.pi * tone * t)).astype(np.int16)
                    data = BytesIO()
                    wavfile.write(data, rate, pcm)
                    samples = read_audio(data.getvalue())
                    self.assertEqual(len(samples), RATE)
                    rms = np.sqrt(np.mean(samples[100:-100] ** 2))
                    if tone == 400:
                        self.assertAlmostEqual(rms, 0.5 / np.sqrt(2), delta=0.001)
                    else:
                        self.assertLess(rms, 0.001)

    def test_rejects_stereo_unsigned_and_low_rate_audio(self):
        for rate, samples in [(RATE, np.zeros((20, 2), dtype=np.int16)),
                              (RATE, np.zeros(20, dtype=np.uint8)),
                              (2000, np.zeros(20, dtype=np.int16))]:
            stream = BytesIO()
            wavfile.write(stream, rate, samples)
            with self.assertRaisesRegex(ValueError, "signed mono PCM"):
                read_audio(stream.getvalue())

    def test_segments_match_wheeze_flags_and_boundaries(self):
        rows = list(read_recording(archive(STEMS[:1]), STEMS[0]))
        self.assertEqual([(c.wheeze, len(s)) for c, s in rows],
                         [(0, 2000), (0, 2000), (1, 2000), (1, 2000)])

    def test_cycle_beyond_audio_raises(self):
        zf = archive(STEMS[:1], labels="0 3 0 1")
        with self.assertRaises(ValueError):
            list(read_recording(zf, STEMS[0]))
