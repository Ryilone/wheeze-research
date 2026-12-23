"""Synthetic checks. Assertions report booleans or counts, never waveforms."""

import unittest

import numpy as np
from scipy.signal import welch

from examples.backgrounds import mix
from wheeze.data import RATE, CycleSet


def cycle_set(recordings):
    """Build cycles from (patient, waveform, cycle lengths, labels) rows."""
    signals, stems, bounds, people, labels = [], [], [], [], []
    for index, (person, sound, lengths, flags) in enumerate(recordings):
        edges = np.cumsum([0, *lengths])
        for left, right, flag in zip(edges[:-1], edges[1:], flags):
            signals.append(sound[left:right].copy())
            stems.append(f"{person}_{index}")
            bounds.append((left / RATE, right / RATE))
            people.append(person)
            labels.append(flag)
    blank = np.zeros(len(labels), int)
    return CycleSet(signals, np.array(stems), np.array(bounds), np.array(people),
                    blank.astype(str), np.array(labels), blank)


def noise(seed, count=6000):
    return np.random.default_rng(seed).standard_normal(count)


def tone(hz, count=6000):
    return np.sin(2 * np.pi * hz * np.arange(count) / RATE)


def rms(x):
    return np.sqrt(np.mean(x ** 2))


def same(left, right):
    return len(left) == len(right) and all(map(np.array_equal, left, right))


class MixTests(unittest.TestCase):
    def test_common_level_cycle_order_and_no_clipping(self):
        target = cycle_set([(1, 5 * noise(1), (2500, 3500), (0, 1)),
                            (2, .01 * noise(2), (6000,), (0,))])
        before = [wave.copy() for wave in target.signals]
        real, placebo, summary = mix(target, cycle_set([(9, noise(3, 9000), (9000,), (0,))]), seed=4)
        for output in (real, placebo):
            self.assertEqual([len(x) for x in output], [2500, 3500, 6000])
            for part in (slice(0, 2), slice(2, 3)):
                clean = np.concatenate(before[part])
                added = np.concatenate(output[part]) - clean
                self.assertAlmostEqual(rms(added) / rms(clean), 10 ** (-6 / 20), places=9)
        self.assertGreater(max(map(np.max, real)), 1)
        self.assertTrue(same(before, target.signals))
        self.assertEqual(summary, {"recordings": 2, "mixed_recordings": 2,
                                   "mixed_cycles": 3, "reflected_recordings": 0})
        self.assertTrue(all(type(value) is int for value in summary.values()))

    def test_donors_are_other_wheeze_free_people_chosen_uniformly(self):
        target = cycle_set([(1, noise(i, 2000), (2000,), (0,)) for i in range(200)])
        target.y = None  # Any use of target labels would fail.
        donors = cycle_set([(1, tone(300), (6000,), (0,)), (2, tone(600), (6000,), (0,)),
                            (3, tone(900), (3000, 3000), (0, 1)), (3, tone(900), (6000,), (0,)),
                            *[(4, tone(1200), (6000,), (0,))] * 9])
        real, _, _ = mix(target, donors, seed=5)
        peaks = [round(np.argmax(np.abs(np.fft.rfft(a - b))) * RATE / 2000)
                 for a, b in zip(real, target.signals)]
        self.assertEqual(set(peaks), {600, 1200})
        self.assertTrue(70 < peaks.count(600) < 130)  # Not weighted by recordings.

    def test_excerpt_is_contiguous_and_reflects_when_short(self):
        target = cycle_set([(1, noise(1, 4000), (1500, 2500), (0, 0))])
        for count in (9000, 1500):
            donor = noise(7, count)
            real, _, summary = mix(target, cycle_set([(2, donor, (700, count - 700), (0, 0))]), seed=8)
            added = np.concatenate(real) - np.concatenate(target.signals)
            added /= rms(added)
            full = donor if count > 4000 else np.pad(donor, (0, 2500), mode="reflect")
            start = int(np.argmax(np.correlate(full, added, "valid")))
            expected = full[start:start + 4000]
            self.assertTrue(np.allclose(added, expected / rms(expected)))
            self.assertEqual(summary["reflected_recordings"], int(count < 4000))

    def test_selection_is_reproducible_and_preserves_unselected(self):
        target = cycle_set([(i, noise(i, 2000), (900, 1100), (0, 0)) for i in range(40)])
        donors = cycle_set([(90, noise(90), (6000,), (0,)), (91, noise(91), (6000,), (0,))])
        first = mix(target, donors, seed=3, probability=.5)
        again = mix(target, donors, seed=3, probability=.5)
        self.assertTrue(same(first[0], again[0]) and same(first[1], again[1]))
        self.assertFalse(same(first[0], mix(target, donors, seed=4, probability=.5)[0]))
        kept = [[np.array_equal(a, b) for a, b in zip(output, target.signals)] for output in first[:2]]
        self.assertEqual(kept[0], kept[1])
        self.assertEqual(kept[0][::2], kept[0][1::2])  # Whole recordings only.
        self.assertEqual(kept[0].count(False), first[2]["mixed_cycles"])
        self.assertTrue(0 < first[2]["mixed_recordings"] < 40)
        none = mix(target, donors, seed=3, probability=0)
        self.assertTrue(same(none[0], target.signals) and same(none[1], target.signals))

    def test_placebo_matches_spectrum_but_not_waveform(self):
        count = 80000
        donor = np.convolve(noise(5, count), np.ones(8) / 8, "same") + .5
        target = cycle_set([(1, noise(1, count), (count,), (0,))])
        real, placebo, _ = mix(target, cycle_set([(2, donor, (count,), (0,))]), seed=6)
        a, b = real[0] - target.signals[0], placebo[0] - target.signals[0]
        bands = [welch(x, RATE, nperseg=1024, detrend=False)[1][:512].reshape(8, 64).sum(1)
                 for x in (a, b)]
        self.assertTrue(np.allclose(bands[1][:3], bands[0][:3], rtol=.12))
        self.assertLess(abs(np.corrcoef(a, b)[0, 1]), .05)

    def test_invalid_inputs_fail(self):
        target = cycle_set([(1, noise(1), (3000, 3000), (0, 0))])
        with self.assertRaisesRegex(ValueError, "different patient"):
            mix(target, target, seed=1)
        donors = cycle_set([(2, noise(2), (6000,), (0,))])
        target.bounds[1] += .1
        with self.assertRaisesRegex(ValueError, "Gap"):
            mix(target, donors, seed=1)


if __name__ == "__main__":
    unittest.main()
