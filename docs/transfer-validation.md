# What changed on training patients?

The 77 ICBHI training patients contributed 4,025 cycles. Of those, 38 patients contributed 786 wheezing cycles. The five [validation assignments](transfer.md#selection-on-training-patients) each predict every cycle once from a model that excluded the patient. They reuse the same people, so the five rows below cannot be added together.

The [training report](../reports/transfer_stress.json) gives patient counts under `train` and separates calibration on these predictions from the more demanding nested check. Neither stage includes a recording from the 49 ICBHI test patients.

## Does recording context help?

Average precision (AP) measures how well each method ranks wheezing cycles. The grouped column uses five patient folds balanced by cycle counts and labels. The recorder column pools separate ICBHI recorder exclusions. HF_Lung_V1 fitting clips are available to the joint branch throughout.

| Prediction used | Grouped AP | Recorder AP |
|---|---:|---:|
| Periodicity model | 0.8080 | 0.8064 |
| Contrast network | 0.8062 | 0.7985 |
| Compressed network | 0.8360 | 0.8142 |
| Compressed network with auxiliary audio | 0.8282 | 0.8319 |
| Previous three models with context | 0.8705 | 0.8638 |
| Four models, one cycle in isolation | 0.8480 | 0.8455 |
| Four models with context, before the final support term | 0.8930 | 0.8928 |
| Four models with full session support | 0.8929 | 0.8927 |

The joint network did better under recorder exclusion and slightly worse on ordinary patient folds than the same architecture trained only on ICBHI. In these training predictions, the largest change for the four-model blend came from incorporating recording context. The test comparison changes multiple things at once. It cannot isolate the effect of context or additional audio.

The final support term had little effect on AP and left the primary decisions unchanged. Removing it and recalibrating gave a higher minimum of 182 correct calls with zero false alarms on complete ICBHI training assignments. We retained the term because the lower cutoff without it admitted more false alarms in exploratory checks on external audio. This choice trades away training recall.

### Development check on HF_Lung_V1

The [evaluation report](../reports/transfer.json) records the comparison under `auxiliary_development`. There were 477 clips from 23 reserved dates. We scored all 2,385 three-second windows for context. We excluded 12 with short wheeze overlaps from this separate calculation, leaving 694 positive and 1,679 negative windows.

| Decision rule | True positives | False alarms | Precision | Recall |
|---|---:|---:|---:|---:|
| Previous primary | 638 | 562 | 53.2% | 91.9% |
| Transfer primary | 583 | 356 | 62.1% | 84.0% |
| Transfer 99% rule | 190 | 18 | 91.3% | 27.4% |
| Transfer strict without the support term or omission check | 175 | 18 | 90.7% | 25.2% |
| Transfer strict | 33 | 0 | 100% | 4.8% |

The two strict rules use separately selected cutoffs. The final rule eliminated 18 false alarms here and missed 142 additional positives. These clips influenced model design, lack patient IDs and have window labels derived from event times. They cannot provide independent validation or contribute to the ICBHI counts.

## How much did the thresholds cost?

The following table reports **true positives / false positives** for training predictions at each common cutoff. The last column counts distinct patients with a strict positive call.

| Assignment | Primary | 99% rule | Strict | Patients called by strict |
|---|---:|---:|---:|---:|
| Grouped | 653 / 136 | 288 / 1 | 165 / 0 | 11 |
| ICBHI recorder | 644 / 126 | 268 / 1 | 141 / 0 | 11 |
| Shuffled 42 | 654 / 131 | 292 / 1 | 175 / 0 | 12 |
| Shuffled 617 | 655 / 142 | 298 / 3 | 183 / 0 | 10 |
| Tone | 655 / 148 | 278 / 2 | 164 / 0 | 11 |

- **Primary** at −1.504112 had minimum values of 81.9% pooled recall, 60.5% mean patient recall and 81.6% pooled precision, rounded to one decimal place. Patients with many wheezing cycles strongly influence pooled results.
- **99% rule** at 4.317374 had minimum recall of 34.1%. The closest row to the precision boundary had 298 true positives among 301 calls, or 99.003%.
- **Strict** at 7.109138 had no false alarms on these calibration predictions. It detected only 17.9% to 23.3% of annotated wheezes across the five assignments. In the grouped assignment, 27 of 38 patients with a wheeze had no detection. Full-precision cutoffs are in the JSON.

The label distribution differs across chest sites. Of 399 training breaths with matched multichannel boundaries, 116 had a mix of positive and negative sites. These 116 breaths supplied 696 site-specific cycles and 67 of the 136 primary false alarms in the grouped predictions. A signal on another microphone can be informative even when that microphone's flag differs.

### Missing recordings and influential patients

With complete sessions alone, a cutoff of 6.976975 would have detected at least 151 wheezes per assignment at zero false alarms. Recomputing each score with one other recording removed could make one negative cross that boundary. The stricter rule prevented that failure on training predictions. At least 111 true positives in every assignment remained above the new cutoff under every single-recording omission. These checks retain the target recording and all its cycles.

With the acoustic scores fixed, omitting each patient in turn from strict threshold selection gave cutoffs between 4.8440 and 7.1136. Applying each recalculated threshold to that omitted patient's complete session produced **one to three false alarms** per assignment. A zero-error calibration result can disappear with a small change in which patients set the threshold.

## Nested validation

Each outer patient group receives predictions from models fitted on the other four groups. Those four groups also supply the five inner assignments that determine the cutoffs. This means a patient's labels cannot set the cutoff used for that patient's outer predictions. Earlier design exploration still used these training patients.

| Rule | Groups with cutoff | True positives | False alarms | Misses | Precision | Recall | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Primary | 5/5 | 665 | 170 | 121 | 79.6% | 84.6% | 92.8% |
| 99% rule | 5/5 | 252 | 1 | 534 | 99.6% | 32.1% | 86.7% |
| Strict | 3/5 | 85 | 0 | 701 | 100.0% | 10.8% | 82.6% |

The strict rule made **85 correct calls and zero false alarms**, missing 701 of 786 annotated wheezes. In two outer groups (2 and 3 in the JSON), no threshold met the inner constraints. All 1,609 cycles in those groups count as negative predictions, including 314 misses. The 100-call constraint applies to each full inner calibration assignment. It places no lower bound on how many calls a much smaller outer group can receive.

The [patient breakdown](../reports/nested_patients.json) shows why these cycle counts need context. Six of the 38 patients with wheezing cycles contributed all 85 strict detections, including 36 from one patient. At the 99% rule, 12 patients had at least one correct detection. The primary cutoff reached 32. When each of the 38 patients has equal weight, mean recall was 3.9% for strict, 13.2% for the 99% rule and 64.2% for primary.

For this reference run, we saved the four acoustic outputs of each patient-disjoint fit while comparing scoring methods. After fixing the final score, patient recall floor and missing-recording safeguard, we verified the fold membership and original results, then recomputed the scores and selected the cutoffs separately within each outer training set. The preprocessing and fitted branches were unchanged. The command below repeats the complete experiment from audio without a cache. These development results measure the stability of cutoff selection on familiar patients. The ICBHI test results appear separately in the [README](../README.md).

## What else was tried?

Development included event-time supervision, matching tonal peaks across simultaneous microphones, added interference, alternative periodicity features and learned combinations of the scores. Some choices improved an individual validation result but reduced recall or increased false alarms on another recording source. The repository reproduces the chosen experiment and its principal controls. Exploratory variants are outside the reference pipeline.

After freezing the evaluation, we also tried voting by score percentile and learning a second classifier on the training predictions. We fitted those combinations on inner predictions and checked them on the excluded training patients. None reached 99% precision while exceeding the previous recall. They did not enter the test evaluation.

A separate [training annotation check](../reports/annotation_audit.json) counted 1,064 detailed wheeze events. Any positive-duration intersection with a cycle counted as event overlap. There were 62 cycles with a wheeze flag but no overlapping event, and 78 with an event but no flag. Two patients contributed 122 of the 140 disagreements. File matching, boundary choices and annotation differences are all possible explanations. We kept the original cycle flags and every ICBHI cycle. The model never reads these extra event files.

External development checks also used resampled events from [SPRSound](https://github.com/SJTU-YONGFU-RESEARCH-GRP/SPRSound) (Q. Zhang et al., IEEE TBioCAS, 2022, BioCAS 2022 training set) and short windows from [Fraiwan et al., Mendeley Data, version 3](https://doi.org/10.17632/jwyy9np4gv.3). Both sources are provided under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Their event and recording targets differ from ICBHI cycle flags. No audio from either source enters the final fit or the benchmark counts.

## Reproduce the checks

After the [setup and data download](../README.md#train-from-scratch), run

```bash
python -m wheeze.transfer --stress-test --output-dir runs/reproduction
```

To regenerate the patient breakdown, rerun the five outer fits on the same backend. The script requires the original grouped score fingerprint and checks the confusion matrix of each outer group before printing the aggregate counts. It uses the inner cutoffs saved by the previous command.

```bash
python -m examples.nested_patients --training-report runs/reproduction/transfer_stress.json
```

Use `validation.calibration` for the per-assignment counts and AP, `validation.missing_recording_check` for the single-recording omissions and `stress_test.pooled_confusion` for the nested results. The stress test writes only the training report. The [full protocol](transfer.md) explains the cutoffs and why perfect precision cannot be assumed on new patients.
