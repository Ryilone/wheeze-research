# Does another breathing sound act like noise?

[Overview](../README.md) · [Experiment](../examples/background_pilot.py) · [Signal mixing](../examples/backgrounds.py) · [Aggregate results](../reports/background_pilot.json)

**The mixtures masked detections.** We considered adding recordings from other training patients to teach a model to ignore misleading backgrounds. Before training with them we tested how those sounds affected a fixed detector. The new input removed more false calls than it added, and it hid too many previously detected wheezes. We stopped this experiment without retraining on mixtures or evaluating any test patient.

This separate CPU experiment uses the [periodicity model](../wheeze/periodicity.py) alone. It measures recurring waveform patterns within frequency bands. The model, a regularized logistic regression, uses only the current cycle. Results here are from the **77 ICBHI training patients** and have no diagnostic use.

## Original and modified signals

Each row covers the same 4,025 cycles from 526 recordings, including 786 wheezes. Each of the five outer patient folds has its own model. We selected a cutoff for F1 on five inner patient folds using clean signals, fitted on everyone in that outer training set, then applied the same model and cutoff to all three versions of its held-out recordings.

| Input | True calls | False calls | Precision | Recall | Accuracy | Patients with a true call | Patients with a false call |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 573 | 189 | 75.20% | 72.90% | 90.01% | 31 | 30 |
| Added breathing sound | 497 | 166 | 74.96% | 63.23% | 88.70% | 30 | 32 |
| Added artificial noise | 456 | 136 | 77.03% | 58.02% | 88.42% | 25 | 25 |

We set two conditions before looking at the results.

1. **The other recording must create more false calls than both controls.** There were 30 more false calls than with matched noise, with a 95% patient bootstrap interval of 14 to 49. But there were 23 fewer than on the original recordings. Fifteen false calls appeared and 38 disappeared. The number of people with a false call rose from 30 to 32.
2. **At least 90% of the original true calls must survive.** The real backgrounds removed 77 detections and added one. They retained 496 of 573 original detections, or 86.6% (95% interval 79.8% to 93.8%). The rule uses the observed fraction. The interval includes 90%.

Both comparisons use the same 2,000 resamples of whole patients with seed 42, holding fitted predictions fixed. They describe sensitivity to the patients in this sample. They omit variation in the models and background draws.

A separate strict cutoff just above the highest score on an inner-fold negative found 95 of 786 wheezes on clean outer folds, 61 with added breathing sounds and 52 with artificial noise. Each made zero false calls in this development check. The 95 clean hits came from 14 people and represented just 12.1% recall. These observations establish no test-set precision. A fold without an eligible strict cutoff contributes all its missed wheezes.

## How we constructed the comparison

- Draw a patient uniformly from the fitting patients with no annotated wheezes, then one of that person's recordings uniformly. Draw a continuous excerpt spanning the target recording's annotated cycles. In 137 of 526 draws the selected recording was too short, so we extended it by reflection. A donor recording could be drawn more than once.
- Add this sound 6 dB below the target's root mean square amplitude over the annotated portion of the recording. Make a paired control by adding Gaussian noise at the same level, shaped to the smoothed power spectrum of the same excerpt. Reuse the original cycle boundaries and recompute all features.
- Use seed 20261223 plus the zero-based fold number. The add-on signal is independent of the target's wheeze flag. No outer patient supplies the background, and the fitting recordings are unchanged.

The original annotations describe the unmodified audio. A donor without an annotated wheeze may still contain other breathing sounds, equipment noise or missed events. The artificial control changes timing and tonal sharpness. Retaining a detection is only a proxy for audibility. This check cannot establish what a listener would hear or whether training with mixtures would help.

## Reproduce on CPU

After the [CPU setup and ICBHI download](../README.md#train-from-scratch), run these commands from the project root. No additional sound collection or neural network is needed. The reference CPU replay took 52 seconds. The final comparison checks an exact replay in the reference environment.

```bash
python -m unittest tests.test_backgrounds tests.test_background_pilot
mkdir -p runs
probe=$(mktemp runs/background.XXXXXX)
python -m examples.background_pilot > "$probe"
cmp reports/background_pilot.json "$probe"
```
