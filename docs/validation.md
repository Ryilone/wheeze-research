# Will the selected cutoffs transfer to other patients?

*ICBHI-only results. The [transfer experiment](transfer.md) uses the same patient split and introduces separate decision rules.*

This analysis uses only the 4,025 cycles from the 77 training patients. Of these, 786 cycles from 38 patients contain an annotated wheeze. Every validation score comes from a model that excluded the corresponding patient. The [protocol](protocol.md) separates choosing the cutoff from estimating how well that choice transfers.

## What the acoustic models contribute

Average precision (AP) summarizes a ranking over thresholds. These values pool all five original patient folds. The duration control uses log cycle length and its square as inputs. It tests whether duration alone explains the ranking.

| Input and model | Out-of-fold AP |
|---|---:|
| Duration only | 0.1637 |
| Original logistic baseline | 0.6586 |
| Periodic structure | 0.8080 |
| Contrast spectrogram | 0.8062 |
| Compressed spectrogram | 0.8360 |
| All three, cycle only | 0.8411 |
| All three, with session context | 0.8705 |

## Selecting the strict cutoff

On the original five folds alone, the highest recall at 99% precision was 46.7% (367 true positives and 3 false positives). Recall in the weakest fold was only 20.4%. That single-assignment cutoff was never applied to test patients.

Requiring the same cutoff to reach 99% precision on all four assignments gave the results below. Each row uses the **same 786 positive and 3,239 negative cycles**. The rows must not be added together.

| Training assignment | AP | True positives | False positives | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Original patient folds | 0.8705 | 346 | 3 | 99.14% | 44.0% |
| Leave one recorder type out, pooled | 0.8638 | 351 | 3 | 99.15% | 44.7% |
| Shuffled patients, seed 42 | 0.8640 | 343 | 3 | 99.13% | 43.6% |
| Shuffled patients, seed 617 | 0.8715 | 343 | 2 | 99.42% | 43.6% |

### How much evidence was there for each recorder?

The recorder holdout pooled 351 correct detections and three false alarms. Each fit excluded all patients who had used the held-out device, including their audio on other devices. A patient can contribute to several rows, but each cycle appears once. These predictions helped choose the cutoffs, so this breakdown describes calibration.

| Held-out recorder | Patients | Positive cycles | Negative cycles | Primary false alarms | Strict detections | Strict false alarms | Strict precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| AKGC417L | 16 | 479 | 1,962 | 98 | 189 | 2 | 98.95% |
| Litt3200 | 1 | 20 | 8 | 4 | 14 | 0 | 100.00% |
| LittC2SE | 23 | 170 | 424 | 1 | 106 | 0 | 100.00% |
| Meditron | 40 | 117 | 845 | 25 | 42 | 1 | 97.67% |

Two recorder types fell below 99% even though pooled precision exceeded it. The primary rule flagged half the Litt3200 negatives. At the strict cutoff the same device had zero false alarms, but all eight negative cycles came from one patient. That provides little evidence about error rates on another patient.

The [recorder breakdown](../reports/recorder_validation.json) can be regenerated from the training report on the same backend. The [script](../examples/recorder_validation.py) repeats the four recorder fits and verifies that the pooled counts match at every frozen cutoff. It reads only training recordings. To use a different backend, first make a training report there.

```bash
python -m wheeze --stress-test --output-dir runs/reproduction
python -m examples.recorder_validation --training-report runs/reproduction/stress.json
```

## Estimating transfer with nested validation

For each outer fold, the other patients supplied all four inner prediction sets and all thresholds. The outer fold then received a score from a model fitted on those same remaining patients. Each outer cycle contributes once to the pooled results.

| Rule | True positives | False positives | Misses | Precision | Recall | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Primary | 535 | 100 | 251 | 84.25% | 68.1% | 91.3% |
| Strict | 295 | 1 | 491 | 99.66% | 37.5% | 87.8% |
| Conservative | 193 | 1 | 593 | 99.48% | 24.6% | 85.2% |

### Cutoff variation

The five rows below show the score cutoffs chosen **without** the named patient group. The final row uses all training patients to choose the cutoffs for the test run. Scores are uncalibrated, so the same number can produce different error rates across fits.

| Excluded fold | Patients excluded | Primary cutoff | Strict cutoff | Conservative cutoff | Strict detections / wheezes | Strict false alarms |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 15 | 1.373 | 3.041 | 4.806 | 28 / 157 | 0 |
| 1 | 13 | 0.403 | 3.349 | 4.850 | 51 / 158 | 0 |
| 2 | 17 | 0.274 | 3.229 | 4.069 | 66 / 158 | 0 |
| 3 | 16 | 0.491 | 3.424 | 3.582 | 89 / 156 | 1 |
| 4 | 16 | 0.659 | 3.314 | 4.176 | 61 / 157 | 0 |
| All training patients used | 0 | 0.341 | 2.691 | 4.313 | — | — |

The strict cutoff selected on all training patients was lower than every inner estimate. The nested precision of 99.66% rested on one false alarm, and strict recall ranged from 17.8% to 57.1% by outer fold. The final refit uses more observations and more optimization steps, so its score scale can shift. None of these estimates establishes 99% precision on new patients.

During development, multiple feature sets, augmentations, classifiers, score scales and pooling rules were explored on these same patients. The nested procedure isolates threshold selection. It cannot remove optimism from that earlier model search.

The first command above also reproduces the [nested training report](../reports/stress.json). The [main results](../README.md) use the separate test patients.
