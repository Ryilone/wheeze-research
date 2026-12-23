# Earlier transfer model results

This page records the experiment preceding the [timed model](../README.md). It used ICBHI and HF_Lung_V1. The ICBHI-only ensemble was the reference for this comparison. The later timed model uses the transfer result as its reference.

The task is binary classification of expert-segmented breathing cycles. All models use the same patient-separated ICBHI split. The [transfer protocol](transfer.md) and [training analysis](transfer-validation.md) explain the selection rules. Research and education only.

## Results on 49 held-out patients

The transfer model found **430 of 606 wheezing cycles** at its primary cutoff. Compared with the previous ICBHI-only ensemble, it detected **57 more wheezes** and made **18 more false alarms**. Accuracy rose from 77.1% to 78.4%. Always predicting no wheeze still scored 78.9% accuracy while missing every wheeze.

**Neither the 99% nor the 100% precision target was met.** We required the strict cutoff to reach 100% wheeze precision while improving both accuracy and recall. Only 44 of its 136 positive calls matched the annotation, and it missed 562 wheezing cycles.

| Model or cutoff | Accuracy | Recall | Wheeze precision | F1 | AP | True positives | False alarms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Always predict no wheeze | 78.9% | 0.0% | Undefined | 0.000 | 0.211 | 0 | 0 |
| Logistic regression | 72.8% | 45.5% | 38.0% | 0.414 | 0.327 | 276 | 451 |
| Previous ICBHI ensemble | 77.1% | 61.6% | 46.7% | 0.531 | 0.391 | 373 | 426 |
| **Transfer, primary** | 78.4% | 71.0% | 49.2% | 0.581 | 0.440 | 430 | 444 |
| Transfer, 99% rule | 78.3% | 17.5% | 46.3% | 0.254 | 0.440 | 106 | 123 |
| Transfer, strict | 77.2% | 7.3% | 32.4% | 0.119 | 0.440 | 44 | 92 |

We chose all three cutoffs on training patients. **Primary** favors recall. The **99% rule** requires at least 99% precision on each training assignment. **Strict** requires at least 100 correct calls per assignment and zero false alarms, even when one other recording is missing. On test patients, raising the cutoff reduced precision from 49.2% to 46.3% and then to 32.4%.

Precision is the fraction of predicted wheezes that match the annotation. Recall is the fraction of annotated wheezes detected. F1 is their harmonic mean. Average precision (AP) summarizes the ranking across cutoffs, so the three transfer rows have the same AP. If both labels are pooled, micro precision equals accuracy.

![Precision–recall curves and false positive rates by recorder. The transfer model lowered the Litt3200 false positive rate from 92.7% to 85.2% and raised it on the other two recorders.](../reports/transfer.svg)

### How much did the model improve?

We resampled all 49 test patients with replacement 2,000 times, keeping each patient's cycles together. Each comparison uses the same patient draws and the two primary cutoffs. Intervals reflect differences in patient mix and omit training and model selection uncertainty.

| Metric | Primary estimate (95% interval) | Change in percentage points (paired 95% interval) |
|---|---:|---:|
| Accuracy | 78.4% (70.4–85.1%) | +1.36 (+0.06 to +2.87) |
| Recall | 71.0% (59.7–81.1%) | +9.41 (+4.53 to +13.95) |
| Wheeze precision | 49.2% (34.2–63.6%) | +2.52 (−0.57 to +4.84) |

The precision interval for the **change** includes zero. The accuracy gain was small. Mean recall across the 26 patients with wheezing cycles rose from 55.2% to 63.6%. The transfer model still missed every wheeze in four of them. Five patients contributed 309 of the 606 annotated wheezes, so pooled recall gives those five considerable weight.

### What happened to the precision targets?

**The training results did not generalize.** AP fell from 0.893 on grouped training predictions to 0.440 on test patients. In [nested validation](transfer-validation.md#nested-validation), the strict procedure made 85 correct calls with zero false alarms. Those detections came from only six training patients. On test it made 92 false alarms, and 18 of the 26 patients with wheezing cycles had no correct detection.

**Errors clustered by recorder.** The Littmann 3200 accounted for 78 of 92 strict false alarms. At the primary cutoff, false alarms on this device fell from 331 to 304, still 85.2% of its negative cycles. False alarms on the other recorders rose from 95 to 140. A separate check after scoring found that all 92 strict false alarms lacked an exactly aligned second microphone. Equipment, patient mix and recording conditions vary together, so these counts cannot establish cause.

**Changing the threshold could not meet the goal.** We needed at least 374 detections with zero false alarms for 100% precision and both improvements. At 374 detections the 99% goal would permit three false alarms. In a retrospective check, no threshold with positive calls reached even 99%. The highest precision compatible with both improvements on this ranking was 51.0% (381 true positives, 366 false alarms). This check did not change any prediction.

<details>
<summary>Could reweighting the models reach 99%?</summary>

On these patients, any nonnegative weighted average of the six scores could detect **at most 3 of 606 wheezing cycles** at 99% or 100% precision. Three is an upper bound. We did not select new weights or make new calls.

The [audit](../reports/ranking_audit.json) used the four acoustic model scores and the two ensemble scores with context. We repeated the final fit and verified the original fingerprints of the combined scores. For **603 of 606** wheezing cycles, at least one negative cycle scored as high or higher on every input. Any rule that can only increase its score when one input rises would have to flag that negative too.

At 99% precision, one false alarm requires at least 99 true positives. Even detecting all 606 wheezes would permit only six false alarms. Just 12 positives have six or fewer negatives above or tied with them on every input. That leaves too few detections to afford even one false alarm, so the zero-error limit of three applies.

This [retrospective bound](../examples/audit_ranking.py) covers monotone combinations of the six scores on this refit. It says nothing about new features, unrestricted decision rules or other patients.

</details>

## Reproduce the earlier comparison

Follow the [environment setup](../README.md#train-from-scratch) and download ICBHI and HF_Lung_V1. Run from the project root with the environment active.

```bash
python -m wheeze --output-dir runs/earlier
python -m wheeze.transfer --stress-test --output-dir runs/earlier
python -m wheeze.transfer --output-dir runs/earlier
python -m examples.verify_reports --report-dir runs/earlier
python -m examples.audit_ranking --report runs/earlier/transfer.json
```

The transfer selection fingerprint for the original MPS run is `1416fa5555e0c276f069d8fb47a0d7cac24acdb8c5634e1c099651641f010443`. To enforce it, add `--device mps --expect-selection` followed by the fingerprint to the transfer evaluation. A mismatch stops the program before it reads the test examples.

Two complete MPS runs on Apple Silicon with Python 3.13.13 and four CPU threads produced byte-identical transfer JSON and SVG files in 17 minutes 34 seconds and 15 minutes 30 seconds, excluding downloads. The nested fits took about 77 minutes. Timing and numerical results depend on the machine.

The [saved transfer report](../reports/transfer.json) and [nested training checks](../reports/transfer_stress.json) can be checked without training, data or ML dependencies.

```bash
python3 -m examples.verify_reports
```
