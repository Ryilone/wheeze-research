# Detecting wheezes in later SPRSound releases

**The new strict rule made 10 calls in eight children. All 10 were correct, but it missed 800 of 810 wheezes.** Its observed wheeze precision was 100% and recall was 1.23%. It made no calls in 2025, the release with the most wheezes. Ten correct calls cannot establish perfect precision on new patients.

**The new primary rule detected 42 more wheezes and made 335 fewer false calls than the original primary rule.** Accuracy rose from 79.37% to 82.04% and recall from 72.35% to 77.53%. The interval for the change in recall includes a small loss. Only 21.08% of its calls matched a wheeze. In 2025 alone, accuracy fell by 2.97 percentage points.

These are separate decisions on the same annotated events. No single decision improved both measures over the original primary rule at 99% or 100% wheeze precision. This research exercise cannot diagnose disease or guide patient care.

[Study plan](replication-plan.md) · [Results by release](#results-by-release) · [Training checks](#what-the-training-checks-predicted) · [Reproduce the comparison](#reproduce-the-comparison)

## What changed since 2022?

The [earlier strict result](confirmation-results.md#a-separate-test-on-sprsound) was two correct calls and no false calls on 1,429 events. We asked whether that held up on three later releases with nonoverlapping patient IDs. The **reference** uses the original network and cutoffs. Its scores and decisions on the original 2022 test children reproduced exactly. On the later releases it made two false calls, both on fine crackles in 2025. The earlier zero-error result did not replicate.

The unchanged primary rule's precision fell from 85.77% in 2022 to 17.91% on the later events. Wheezes were less common. Applying the 2022 recall and false-positive rate to the later mix of 810 wheezes and 13,294 other events would give about **57.40% precision**. In the actual comparison, recall was similar (72.88% and 72.35%) but the share of negative events incorrectly called wheezes rose from 3.29% to 20.20%. These data cannot isolate a cause.

The **challenger** adds two support vector machines and a second spectrogram model trained on the 2022 training children. One machine specializes in distinguishing wheezes from other musical sounds. Disagreement can lower the score. Each model uses one primary cutoff for finding wheezes and a stricter cutoff for limiting false calls. We set both before acquiring the later audio and annotations. Every event below the applicable cutoff counts as negative.

### All three releases together

The [planned comparison](replication-plan.md#evaluation-and-interpretation) gives each of the 14,104 annotated events equal weight. Of 571 children with events, 87 had at least one wheeze. The 810 wheezing events represent 5.74% of the sample. Always predicting no wheeze would give **94.26% accuracy and zero recall**. Both primary rules scored below this accuracy. Balanced accuracy gives equal weight to recall and specificity.

| Decision | TP | FP | FN | TN | Precision | Recall | Accuracy | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Reference primary | 586 | 2,686 | 224 | 10,608 | 17.91% | 72.35% | 79.37% | 0.287 |
| Challenger primary | 628 | 2,351 | 182 | 10,943 | 21.08% | 77.53% | 82.04% | 0.331 |
| Reference strict | 15 | 2 | 795 | 13,292 | 88.24% | 1.85% | 94.35% | 0.036 |
| Challenger strict | 10 | 0 | 800 | 13,294 | 100.00% | 1.23% | 94.33% | 0.024 |

TP and FP count correct and false wheeze calls. FN counts missed wheezes. TN counts correctly rejected events. Wheeze precision is TP divided by all calls. Recall is TP divided by all wheezes. For the full goal, one rule needed at least **587 correct calls with zero false calls**. At 587 detections, the 99% target would allow at most five false calls.

**What if we count both labels?** The strict challenger's 100% applies to ten positive calls. Of its 14,094 negative predictions, 800 missed a wheeze. Micro precision counts both labels together and equals accuracy here, **94.33%**. The mean of the two class precisions was 97.16% with equal weights and 94.65% weighted by the true class sizes. The [evaluation file](../reports/replication.json) gives all four measures under `precision_averages`.

| Decision | Events called | Specificity | Balanced accuracy | Children called | With a correct call | With a false call | Entirely missed out of 87 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Reference primary | 23.20% | 79.80% | 76.07% | 453 | 83 | 414 | 4 |
| Challenger primary | 21.12% | 82.32% | 79.92% | 439 | 85 | 397 | 2 |
| Reference strict | 0.121% | 99.98% | 50.92% | 12 | 10 | 2 | 77 |
| Challenger strict | 0.071% | 100.00% | 50.62% | 8 | 8 | 0 | 79 |

A child can have both correct and false calls. With each child who had wheezes weighted equally, primary recall rose from 78.26% to 83.97%. One child contributed as many as 87 of the new primary rule's 628 detections. The strict challenger detected at most two wheezes per child.

The ranking also changed. Average precision rose from 0.3583 to 0.3878 and ROC AUC from 0.8153 to 0.8749. In 2025 alone, average precision fell from 0.4750 to 0.4394. These metrics summarize the ordering across scores. Neither measures precision at a chosen cutoff.

### Can moving the cutoff close the gap?

**No.** On these 14,104 events, any single cutoff on the challenger score that finds at least 587 wheezes must also make **at least 248 false calls**. At 100% precision it can find at most 245 wheezes (30.25% recall). At 99% precision or better the upper limit is 251. The actual number attainable could be much smaller.

This [offline calculation](../examples/precision_bounds.py) uses only aggregate results after evaluation. We did not try new cutoffs on test patients. The limits apply to this score and these events only.

<details>
<summary>How can an average rule out a cutoff?</summary>

Imagine reading the predictions from highest to lowest score, including tied events together. Average precision (AP) averages the precision at each positive event's position, using the end of its tie group. If a cutoff reaches the <em>i</em>th wheeze with at most <em>F</em> false calls, that wheeze contributes at least <em>i</em> / (<em>i</em> + <em>F</em>) to the sum. Its tie group can include more wheezes, which only increases that lower bound.

A quick check uses AP alone. Every wheeze found before the first false call contributes 1. The remaining contributions are nonnegative, so recall at 100% precision cannot exceed AP. Here that already rules out beating the reference's 72.35% recall. The two known cutoffs tighten the bound.

The strict cutoff found the first 10 wheezes with zero false calls. The primary cutoff found 628 with 2,351 false calls. Suppose a cutoff could find at least 587 with just 247 false calls. Applying the tightest of these limits to each part of the ranking gives

```text
810 × AP ≥ 10
         + sum of i / (i +   247) for i =  11 to 587
         + sum of i / (i +  2351) for i = 588 to 628
         + sum of i / (i + 13294) for i = 629 to 810
```

That would require AP of at least 0.38807448, above the [recorded value](../reports/replication.json) of 0.38784595. Fewer false calls would require an even higher AP. For 100% precision, the same calculation sets the false-call allowance to zero and bounds the detection count. For at least 99%, every false call requires at least 99 detections. With 810 positives, checking the nine integer allowances from zero through eight covers every possibility. The code rounds contributions down and allows a small upward tolerance on AP.

</details>

### How certain are the differences?

The challenger primary rule found 82 wheezes the reference missed and lost 40 that the reference found. It removed 973 false calls and introduced 638. In total, 377 more events were classified correctly.

| Primary metric | Change in percentage points | Paired 95% interval |
|---|---:|---:|
| Accuracy | +2.67 | +1.50 to +3.84 |
| Recall | +5.19 | −0.70 to +11.16 |
| Wheeze precision | +3.17 | +1.52 to +4.88 |

We resampled whole children 10,000 times within each release, keeping both models' predictions together. The [analysis](../replication/uncertainty.py) uses percentile intervals and seed 42. These are separate intervals, conditional on this training run and the number of children in each release. They do not capture variation across future releases. The plan required positive lower endpoints for **both** accuracy and recall to call the joint improvement clearly supported. Recall fell short of that criterion. The new primary rule's own precision interval was 14.98% to 28.01%.

The strict challenger removed both false calls but lost ten detections and added five. It found **10 wheezes compared with 15** for the strict reference. Its recall interval was 0.45% to 2.34%. The paired change was −0.62 percentage points (95% interval −1.87 to +0.74). Both rules made only correct calls in 2023 and 2024. In 2025, the challenger missed all nine wheezes the strict reference detected.

Of the 10,000 resamples, 9,999 had strict challenger calls. Resampling cannot introduce a false call when none was observed, so we omit the resulting precision interval. Even the reference strict interval of 63.64% to 100% rests on just 17 calls.

**How many children with calls might receive a false call?** Zero of eight children with strict challenger calls had any false call. The exact one-sided 95% upper limit is 31.23% under independent, equal-risk sampling of called children. The limits for the other rules were 43.81% for reference strict, 93.46% for reference primary and 92.65% for challenger primary. These limits concern children with at least one false call. They cannot bound event precision, and the risk may vary by child or year.

## Results by release

![Changes in recall and accuracy with paired intervals by release. The strict rule missed 188 wheezes in 2023, 145 in 2024 and all 467 in 2025.](../reports/replication.svg)

| Year | Children with wheeze / with events | Wheezes / events | Reference primary TP / FP | Challenger primary TP / FP | Reference strict correct / calls | Challenger strict correct / calls |
|---|---:|---:|---:|---:|---:|---:|
| 2023 | 35 / 87 | 196 / 2,991 | 134 / 493 | 165 / 403 | 4 / 4 | 8 / 8 |
| 2024 | 21 / 323 | 147 / 7,203 | 134 / 1,493 | 133 / 1,120 | 2 / 2 | 2 / 2 |
| 2025 | 31 / 161 | 467 / 3,910 | 318 / 700 | 330 / 828 | 9 / 11 | No calls |

The primary challenger found 31 more wheezes in 2023 and one fewer in 2024. In 2025 it found 12 more at the cost of 128 extra false calls. Accuracy that year fell from 78.29% to 75.32%. The strict challenger called six children in 2023 and two in 2024. Its **2025 precision is undefined** because it made no calls. Annual comparisons are descriptive. The pooled comparison includes all three years.

<details>
<summary>Which sounds accounted for the errors?</summary>

Each entry is the number of events called a wheeze. Calls in the first two rows are detections. The rest are false calls.

| Expert label | Events | Reference primary | Challenger primary | Reference strict | Challenger strict |
|---|---:|---:|---:|---:|---:|
| Wheeze | 541 | 422 | 446 | 10 | 9 |
| Wheeze with crackle | 269 | 164 | 182 | 5 | 1 |
| Normal | 10,721 | 2,105 | 1,595 | 0 | 0 |
| Fine crackle | 2,266 | 428 | 577 | 2 | 0 |
| Coarse crackle | 99 | 23 | 61 | 0 | 0 |
| Rhonchi | 159 | 93 | 81 | 0 | 0 |
| Stridor | 49 | 37 | 37 | 0 | 0 |

The primary challenger made 510 fewer false calls on normal events, but 187 more across both kinds of crackle. It called 37 of 49 stridor events a wheeze. Only two children in the training data contributed stridor.

</details>

## Which recordings counted?

The [catalog](../replication/catalog.py) found 3,884 recording and annotation pairs. Of these, 390 lacked a patient identifier and could not establish separation. The exclusions were 47 in 2023, 106 in 2024 and 237 in 2025. That last figure is 18.1% of the 2025 pairs, so the exclusion could change the mix of sounds. The [plan](replication-plan.md#patients-and-events) gives all denominators.

- The 3,494 eligible recordings represented 576 distinct numeric IDs. Forty recordings in 2023 had no annotated events. This left 3,454 recordings from 571 children with at least one event.
- We kept every eligible interval, including 226 overlapping an earlier interval. No end needed clipping. The analysis uses expert boundaries and within-recording context. It never searches gaps or identifies wheezes in continuous audio.
- The supplied IDs did not overlap across years or with 2022. No eligible WAV file repeated a 2022 WAV or another eligible file. Decoded recordings were unique across the later files and the 2022 training and inter-subject files. An independent recount from the catalog and annotation files agreed on patient counts, event types, exclusions, overlaps and content hashes.
- A separate [audio audit](../reports/replication_audit.json) compared exact half-second snippets around selected peaks after conversion to 4 kHz. It found no matches across the later releases, between different children within a later release, or between a later release and the 2022 training or inter-subject data, ICBHI training data or HF_Lung_V1 fitting data. All 3,494 eligible recordings contributed snippets. Two ICBHI and one 2022 training recording had no eligible peak.

A new identifier can hide a returning child. A gain change, resampling or noise can hide a reused snippet. HF_Lung_V1 lacks reliable patient identifiers. The later releases come from the same SPRSound project. Their mix of labels, devices and recording conditions may differ from other collections. These results cannot establish performance on unsegmented recordings, other populations or the [ICBHI breathing-cycle task](../README.md#results-on-49-test-patients).

## What the training checks predicted

We used 6,656 annotated events from 243 of the 251 children in the 2022 training list. Of those, 51 children contributed 482 wheezes. In five outer groups, each child received predictions from models fitted without them. Four-fold and five-fold splits within each outer fitting group set the cutoffs. Each row covers the same training children once.

| Nested 2022 decision | TP | FP | FN | TN | Precision | Recall | Accuracy | Children called |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Reference primary | 371 | 87 | 111 | 6,087 | 81.00% | 76.97% | 97.03% | 75 |
| Challenger primary | 414 | 63 | 68 | 6,111 | 86.79% | 85.89% | 98.03% | 54 |
| Reference strict | 33 | 1 | 449 | 6,173 | 97.06% | 6.85% | 93.24% | 14 |
| Challenger strict | 65 | 0 | 417 | 6,174 | 100.00% | 13.49% | 93.73% | 27 |

The new primary rule gained 53 detections and lost ten. It removed 44 false calls and added 20. Both primary rules detected wheezes in 47 of 51 affected children. The new strict rule's 65 correct calls came from 27 children, leaving 24 affected children with no detection. Its zero false calls still allow a 10.5% one-sided upper limit for any false call among called children under the assumptions above.

We compared [multiple features, classifiers, combinations and margins](replication-plan.md#models) on the same training patients. The folds also share fitting data. These checks were optimistic for the challenger. Primary precision fell from 86.79% in training checks to 21.08% on the later releases, and strict recall fell from 13.49% to 1.23%. The nested reference used freshly calibrated cutoffs. The later test uses the earlier model's **original** fixed cutoffs.

### What was locked

The later releases' documentation, filenames, sizes and Git object IDs were known when we designed the comparison. We saved and verified the [training record](../reports/replication_training.json) before acquiring the later recordings and annotations. It includes the [plan](replication-plan.md) and source hashes, cohorts, fitted parameter fingerprints, reference check and full-precision cutoffs. The source, model and data hashes identify the local records. There was no independent timestamp.

| Rule | Primary cutoff | Strict cutoff |
|---|---:|---:|
| Reference | −1.18170 | 4.54602 |
| Challenger | −5.15081 | 5.19338 |

The score scales differ. A lower numerical cutoff on a different scale does not imply greater sensitivity. The challenger's strict cutoff adds a margin of 0.72156 to the largest negative calibration score of 4.47182. The margin is the 75th percentile of the absolute score changes for 360 events that scored at least zero in at least one of the two calibration assignments. It left 46 and 49 detections, respectively, with zero false calls on those same assignments. These counts are part of cutoff selection.

The [input receipt](../reports/replication_inputs.json) links the training record to the bytes of all three releases. The [prediction record](../reports/replication_predictions.json) links those inputs to the refitted weights, scores and decisions. We saved fingerprints of the predictions for **all three years** before joining the event types. The [evaluation](../reports/replication.json) links back to all three records. There were no changes to the plan or cutoffs after acquisition.

**A second run on the same machine reproduced all six files byte for byte.** We repeated the nested training and final fits, verified the cached recordings, and regenerated the training record, input receipt, prediction record, evaluation, snippet audit and figure. This checks reproducibility on these data. Both runs used the same patients and software.

After evaluation, a separate local check rebuilt the event list and sliced the recordings with a different reader. Using the original model code and saved cutoffs, it reproduced the score and decision fingerprints for each year. Separate calculations matched the annual and pooled counts, rankings, patient coverage, risk bounds and 10,000-draw bootstrap intervals. This was a check of the calculations after the outcomes were known. It adds no new patients or independent clinical evidence.

<details>
<summary>SHA-256 fingerprints of the local records</summary>

```text
16c5f6cf7d90f2c998595206fab80043a5054ee881f4b0950f90ae4126e21857  replication_training.json
da416df73940341271ae53af44f7b2648c2267718485a7b29fbbc0278b252bbc  replication_inputs.json
148d15177ebf829442bc7da8a21f2466596f504c5539a6c9c5a8bfd19ac9054b  replication_predictions.json
926c9f6c93fb45bfcf66ab0a88458983cb67296ef87e0f92ea5f2225c7a6a472  replication.json
4230367dce4c487fbab6812e3ad9d7a229ceb55c401c4622e186abf633b49981  replication_audit.json
```

</details>

## Reproduce the comparison

### Check the saved results

Run this from the project root. It needs Python 3.13 and the standard library only.

```bash
python3 -m examples.verify_replication
```

This checks the code manifest, calibration and nested counts, the links among the four records, annual totals, decision metrics and bounds that follow from counts. Verifying individual predictions, patient assignments and the bootstrap draws requires the data and retraining.

### Before training

Review the [source terms](data.md#attribution-and-terms) and follow the [full setup](../README.md#train-from-scratch) through the SPRSound 2022 training download. Include the ICBHI timing files and HF_Lung_V1. Keep the activated environment in the same POSIX shell, from the project root, and stop on any failed command. Use this helper for both replay and independent runs.

```bash
replication_sha256() {
    python -c 'from hashlib import sha256
from pathlib import Path
import sys
print(sha256(Path(sys.argv[1]).read_bytes()).hexdigest())' "$1"
}
```

The reference run used CPython 3.13.13, Apple Silicon, PyTorch MPS and four CPU threads. Nested training took about 65 minutes, downloading the later releases took six minutes and evaluation took three minutes. Peak memory usage reached about 10 GB. A different device, build or numerical environment can change predictions. The check against the original 2022 reference runs **after** all nested fits. On another platform, start with the [independent procedure](#independent-run-on-another-platform).

### Exact replay

The extra 2022 download enables the original reference check. The challenger never scores those events. Training repeats all nested fits, calibrates the challenger, then fits the final models on all training children.

```bash
python -m wheeze.fetch_spr --inter
mkdir -p runs
out=$(mktemp -d runs/spr-replay.XXXXXX)
echo "$out"
device=mps
python -m replication train --device "$device" --output-dir "$out"
python -m examples.verify_replication --training-only --report-dir "$out"
cmp reports/replication_training.json "$out/replication_training.json"
```

Save the SHA-256 printed at the end of training before fetching the later releases. The training file fixes the cutoffs, model fingerprints and file lists. A replay can also check the input and prediction records at their respective stages.

```bash
training=$(replication_sha256 "$out/replication_training.json")
inputs=$(replication_sha256 reports/replication_inputs.json)
predictions=$(replication_sha256 reports/replication_predictions.json)

python -m replication fetch --output-dir "$out" --expect-training "$training" \
  --expect-inputs "$inputs"
python -m replication evaluate --device "$device" --output-dir "$out" \
  --expect-training "$training" --expect-inputs "$inputs" \
  --expect-predictions "$predictions"
python -m examples.verify_replication --report-dir "$out"
cmp reports/replication_inputs.json "$out/replication_inputs.json"
cmp reports/replication_predictions.json "$out/replication_predictions.json"
cmp reports/replication.json "$out/replication.json"
```

The [fetcher](../replication/acquire.py) uses the repository catalog cached by the 2022 download. It verifies existing files or downloads about 665 MB from the [three public releases](data.md#later-sprsound-releases). Evaluation is offline. It refits the final models, checks their weights and verifies the input bytes. The code uses only sound and event boundaries to make predictions. It writes a record of all three years' score and decision fingerprints before joining the event labels.

For the figure and separate check for matching snippets, continue with the same output directory.

```bash
python -m examples.replication_figure --report-dir "$out" > "$out/replication.svg"
cmp reports/replication.svg "$out/replication.svg"
python -m examples.audit_replication --report-dir "$out" > "$out/replication_audit.json"
cmp reports/replication_audit.json "$out/replication_audit.json"
```

### Independent run on another platform

First [rebuild the timed model](../README.md#rebuild-the-timed-model) with the desired device and your own hashes. Keep its three JSON files together. You need `confirmation_plan.json`, `confirmation_stress.json` and `confirmation.json`, with both event cutoffs available and a reproducible 2022 reference fingerprint. Continue in that same shell with its `$out` and `$device`. Define `replication_sha256` as shown [above](#before-training).

```bash
timed=$out
out=$(mktemp -d runs/spr-independent.XXXXXX)
echo "$out"
python -m replication train --device "$device" --output-dir "$out" --reference-dir "$timed"
python -m examples.verify_replication --training-only --report-dir "$out" --reference-dir "$timed"
```

If the original reference check succeeded during the exact replay but the training file differed, compare `environment`, `parameters_sha256`, `cutoffs` and `validation` in the two files. Even a change to metadata changes later record hashes. You can continue as an independent run with your existing `$out` and `$device` by setting `timed=reports`. Keep the new training digest and use your own hashes below.

```bash
training=$(replication_sha256 "$out/replication_training.json")
python -m replication fetch --output-dir "$out" --reference-dir "$timed" \
  --expect-training "$training"
inputs=$(replication_sha256 "$out/replication_inputs.json")
python -m replication evaluate --device "$device" --output-dir "$out" --reference-dir "$timed" \
  --expect-training "$training" --expect-inputs "$inputs"
python -m examples.verify_replication --report-dir "$out" --reference-dir "$timed"
python -m examples.replication_figure --report-dir "$out" --reference-dir "$timed" > "$out/replication.svg"
python -m examples.audit_replication --report-dir "$out" > "$out/replication_audit.json"
```

A changed training record changes later hashes, including the audit link, even if the underlying recordings are identical. Repeating the computation on the same patients supplies no new clinical evidence.

### Resume an interrupted run

Keep the original output directory and the hashes saved at each stage. The commands refuse to replace existing study records. Check that each record is complete before using it. If a write was interrupted, copy only the complete earlier records to a new directory and set `out` to that directory. Regenerate any incomplete figure or snippet audit.

In a new shell, reactivate the environment, define `replication_sha256` again and restore the directory paths, device and saved digests. For independent runs restore `timed` to the directory with the three earlier confirmation records. Keep the same Python environment, reference, device, model source files, dependency pins and study plan.

- **During training**, rerun just the training command. Training starts over. There is no checkpoint.
- **During download**, repeat the fetch command until the input receipt exists. If later files are damaged or missing after that, move damaged files aside. Copy only the training record to a fresh directory and fetch there using the original training and receipt digests for `--expect-training` and `--expect-inputs`.
- **During evaluation**, resolve any input error and rerun the evaluation command. If a complete prediction record exists but the result is missing, start with just the training and input records in a fresh directory. Supply the saved prediction record's SHA-256 with `--expect-predictions` to stop on any mismatch before joining labels. Independent runs still need `--reference-dir "$timed"`.

A prediction mismatch ends the exact replay. If you choose to investigate with an independent run, keep it separate and omit `--expect-predictions`. Compare the per-year `predictions_sha256` fields to see whether the scores or calls changed. Report the discrepancy alongside any new results.
