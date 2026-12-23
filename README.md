# Detecting wheezes in breathing sounds

Can a model recognize a wheeze in a breathing cycle from someone it has never trained on? Start with [36 acoustic features and logistic regression](docs/model.md#a-first-experiment-on-cpu), then compare spectrogram networks and models that look for the same sound at multiple microphones.

**Research and education only.** The target is an expert's wheeze annotation. Wheezing has many possible causes. These models cannot diagnose disease or guide patient care.

[Check results offline](#check-the-saved-results) · [Train from scratch](#train-from-scratch) · [Patient split](#what-counts-as-a-wheeze) · [Precision study](docs/challenge-results.md) · [SPRSound replication](docs/replication-results.md) · [Data and citations](docs/data.md)

## Results on 49 test patients

**No evaluated rule reached 100% wheeze precision while preserving recall on the ICBHI test patients.** Transfer found 430 of 606 wheezes. To meet the goal a rule must make zero false calls and detect at least 430 wheezes. Improving recall takes at least 431 detections. At either count, the earlier 99% target allows four false calls.

**The timed primary model improved on logistic regression.** On the same 2,873 ICBHI cycles, it found 148 more wheezes and made 41 fewer false calls. Accuracy rose from 72.82% to 79.39%, recall from 45.54% to 69.97% and wheeze precision from 37.96% to 50.84%. Compared with transfer, it kept 420 detections, lost 10, gained four and made 34 fewer false calls. That means 28 more correct classifications and six fewer detections overall.

**The [precision follow-up](docs/challenge-results.md) found 7 wheezes and missed 599.** The new rule made 74 and 53 correct calls with no false alarms in two checks on the same training patients. On test patients, only 7 of 48 calls were correct (14.58% precision). Lowering the cutoff to catch more wheezes would retain all 41 false alarms.

**[Later experiments](docs/development-results.md) on the training patients also fell short.** Six more models and several smaller checks did not reach zero false calls at transfer's recall. We did not run them on the test patients.

**ICBHI is a reused benchmark.** No test patient entered a fitting or calibration fold. Prior results on these patients influenced later ideas, including how to check for a tone on another microphone. The [timed study](docs/confirmation-plan.md#what-was-known-before-this-comparison) and [follow-up plan](docs/challenge-plan.md#what-was-known) record that history.

![Correct calls, false calls, missed wheezes and recall on the same 2,873 ICBHI test cycles](reports/overview.svg)

<details>
<summary>Exact results, patient counts and metric definitions</summary>

| Model or rule | Correct calls | Patients called | Wheeze precision | Recall | Accuracy | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Always no wheeze | No calls | 0 | Undefined | 0.00% | 78.91% | 0.000 |
| Logistic regression | 276 of 727 | 32 | 37.96% | 45.54% | 72.82% | 0.414 |
| ICBHI ensemble | 373 of 799 | 26 | 46.68% | 61.55% | 77.06% | 0.531 |
| Transfer | 430 of 874 | 26 | 49.20% | 70.96% | 78.42% | 0.581 |
| Timed primary | 424 of 834 | 26 | 50.84% | 69.97% | 79.39% | 0.589 |
| Timed confirmed | 11 of 41 | 10 | 26.83% | 1.82% | 78.25% | 0.034 |
| Timed strict | 10 of 38 | 10 | 26.32% | 1.65% | 78.28% | 0.031 |
| Refit margin | 7 of 48 | 10 | 14.58% | 1.16% | 77.72% | 0.021 |

A call is a positive prediction. Precision is the fraction of calls that matched a wheeze. Recall is the fraction of all annotated wheezes found. Accuracy counts correct predictions across both classes. Micro precision over both classes equals accuracy. F1 is the harmonic mean of wheeze precision and recall. “Patients called” includes people with false calls.

**Can we fix this by adjusting the existing scores?** Any rule that keeps a positive call when one of the five timed scores rises and the others stay fixed would need [at least 322 false calls](docs/confirmation-results.md#could-a-different-cutoff-meet-all-three-goals) to match transfer's recall. With no false calls, such a rule could detect at most 13 wheezes. These limits apply to those five scores on these test cycles. A different detector may have different limits.

Always predicting no wheeze gives 78.91% accuracy and zero recall. The timed primary model got only 14 more cycles right than that. Its [precision averaged over the two classes](docs/confirmation-results.md) was 70.96% with equal weights and 82.59% weighted by class size.

See the [follow-up results](docs/challenge-results.md), [timed evaluation](docs/confirmation-results.md) and [transfer study](docs/transfer-results.md) for confusion matrices, paired uncertainty intervals and errors by recorder.

</details>

## What counts as a wheeze?

The public [ICBHI 2017 dataset](docs/data.md) contains 6,898 annotated breathing cycles from 126 patients. Wheeze alone or with crackles counts as positive. Crackles alone and neither sound count as negative. Experts supply cycle boundaries. Detecting where a breath starts and ends is outside this task.

The published split puts two patients on both sides. [The loader](wheeze/data.py) moves all 13 of their training recordings to test. Every ICBHI model uses this repaired split. An [independent audit](reports/dataset_audit.json) found zero shared patients, decoded recordings or resampled cycles.

| ICBHI partition | Patients | Recordings | Cycles | Wheezing cycles |
|---|---:|---:|---:|---:|
| Training | 77 | 526 | 4,025 | 786 |
| Test | 49 | 394 | 2,873 | 606 |

![Synthetic spectrograms of filtered noise and the same noise with a falling tone](assets/spectrogram.svg)

A sustained, changing pitch can leave a bright line in a spectrogram. [Try the feature extractor](docs/model.md#a-first-experiment-on-cpu) on these two generated signals without downloading any recordings. Equipment noise can make similar lines.

## How the experiment works

1. **Measure the sound.** The [CPU baseline](examples/baseline.py) measures energy, peak contrast and sustained tones in four frequency bands. It chooses features, regularization and a cutoff on five patient folds.
2. **Train on spectrograms.** The [ICBHI ensemble](docs/model.md) combines a periodicity classifier and two networks. [Transfer](docs/transfer.md) adds stethoscope data from HF_Lung_V1. The [timed network](docs/confirmation.md) also learns from SPRSound and scores 48 time cells per cycle.
3. **Look for supporting evidence.** The timed primary rule combines scores and estimates the recording background. Confirmed requires a matching tone at another microphone or at twice the pitch. Strict adds stronger score and timing requirements. A rejected call counts as negative, so missed wheezes always count.
4. **Test new rules on training patients first.** The [follow-up](docs/challenge-results.md) compared five proposals. Two finalists faced two different five-fold partitions of the same 77 training patients. Each fold rebuilt the models and cutoffs without its evaluated patients. Only the rule for precision passed both checks.

## How far do the findings generalize?

**Two earlier checks each produced only two strict calls.** All four calls matched the annotations, but in each study the strict rule missed more than 99% of wheezes. The studies use different units and rules, so their counts stay separate.

| Evaluation | Primary rule | Strict rule |
|---|---|---|
| [SPRSound 2022](docs/confirmation-results.md#a-separate-test-on-sprsound) · 1,429 annotated events from 41 test children | 223 detections, 37 false calls. 85.77% precision, 72.88% recall. | 2 of 2 calls correct. Missed 304 of 306 wheezes. |
| [SMART-Ped](docs/smartped-results.md) · 1,500 phone recordings from 209 children | 181 detections, 184 false calls. 49.59% precision, 66.79% recall. | 2 of 2 calls correct. Missed 269 of 271 wheezing recordings. |

SPRSound contributed separate training and test children to the timed experiment. SMART-Ped trained new models on five published patient folds. Each pair of folds shares a calibration comparison that restricts strict false alarms to at most one fold. The five folds cannot count as five independent confirmations.

### Did the SPRSound result hold up?

We fixed the rules before downloading the [2023–2025 SPRSound data](docs/replication-results.md). We excluded 390 of 3,884 recordings without IDs. The remaining IDs did not overlap across releases or with 2022. Both models saw the same 14,104 expert-delimited events from 571 children in the same project.

The original model kept its 2022 settings. The new model added acoustic features and a second network. Here, primary and strict are two cutoffs on each model's event score. The ICBHI rules use different evidence from whole breathing cycles.

| Later SPRSound events | Correct calls | Missed out of 810 | Precision | Recall | Accuracy |
|---|---:|---:|---:|---:|---:|
| Original primary | 586 of 3,272 | 224 | 17.91% | 72.35% | 79.37% |
| New primary | 628 of 2,979 | 182 | 21.08% | 77.53% | 82.04% |
| Original strict | 15 of 17 | 795 | 88.24% | 1.85% | 94.35% |
| New strict | 10 of 10 | 800 | 100.00% | 1.23% | 94.33% |

**The new strict rule made 10 correct calls in eight children and missed 800 wheezes.** It missed every wheeze in 79 of 87 children with wheezes. Both false calls by the original strict rule occurred in 2025. The new strict rule made no calls that year, so its 2025 precision is undefined. The 100% observed precision cannot establish how often it will be right on new children.

**The new primary rule detected 42 more wheezes and made 335 fewer false calls overall.** In 2025 alone, it detected 12 more but made 128 extra false calls. Accuracy that year fell from 78.29% to 75.32%. Across all years, always predicting no wheeze would yield 94.26% accuracy with zero recall.

Resampling whole children within years gave paired 95% intervals of +1.50 to +3.84 percentage points for the accuracy change and −0.70 to +11.16 for recall. A small recall loss remains plausible. Neither cutoff improved both over the original primary rule at 99% or 100% precision. [See annual results and limitations](docs/replication-results.md#results-by-release).

**Could a different cutoff do it?** On these events, the new score would need [at least 248 false calls](docs/replication-results.md#can-moving-the-cutoff-close-the-gap) to detect 587 wheezes and beat the original primary rule’s recall. This limit follows from the published ranking metrics without trying more cutoffs on test patients.

### Limitations of the cycle experiment

- **Recording context.** Later breaths and other microphones in the session can affect a prediction. This is an offline analysis with supplied boundaries.
- **Labels.** In [140 of 4,025 training cycles](reports/annotation_audit.json), the wheeze flag disagreed with separate timing labels. We kept every flag and skipped wheeze timing supervision in the affected recordings.
- **Recorders.** The Littmann 3200 supplied eight negative training cycles and 357 negative test cycles. [All 28 false calls from the timed strict rule](docs/confirmation-results.md#where-did-errors-occur) came from this recorder. Patient mix and recording conditions also differed.
- **Patient counts.** Five people contributed 309 of 606 test wheezes. The timed primary model found 69.97% of wheezing cycles but averaged 58.4% recall when each person with wheezes counted equally. HF_Lung_V1 lacks reliable patient IDs. [Duplicate checks](reports/source_audit.json) cannot establish identity across collections.
- **Interference.** An added fan tone triggered the primary rule on 30 of 30 synthetic single-site inputs in one [simulation](docs/confirmation-results.md#interference-checks). Artificial changes show sensitivity to noise and cannot estimate real-world error rates.

## Reproduce the experiment

### Check the saved results

From the project root, use Python 3.13. No data downloads, installations or ML libraries are needed for these checks.

```bash
python3 -m examples.overview
python3 -m examples.retained_recall
```

The [overview](examples/overview.py) recalculates the main metrics from counts, checks the plans, follow-up eligibility and figures, and prints the four evaluations separately. The [recall check](examples/retained_recall.py) compares each timed and follow-up rule with transfer on the same cycles. It counts detections kept, lost and gained, and uses exact fractions before rounding. Reproducing individual predictions and patient bootstrap intervals requires the original data and retraining.

For an [interactive report](examples/result_charts.py), run the following commands and open `runs/wheeze-results.html` locally. Expand **ICBHI by patient** to see how many people had a correct or false call. Expand **SPRSound 2025** to see why precision is undefined when a rule makes no calls. The file contains only aggregate results and works offline.

```bash
mkdir -p runs
python3 -m examples.overview --html > runs/wheeze-results.tmp &&
  mv runs/wheeze-results.tmp runs/wheeze-results.html
```

<details>
<summary>Check each study separately or rebuild the comparison figures</summary>

```bash
python3 -m examples.verify_reports
python3 -m examples.verify_confirmation
python3 -m examples.verify_challenge
python3 -m examples.verify_smartped
python3 -m examples.verify_replication
mkdir -p runs
python3 -m examples.overview --svg > runs/overview.svg
cmp reports/overview.svg runs/overview.svg
python3 -m examples.replication_figure > runs/replication.svg
cmp reports/replication.svg runs/replication.svg
```

</details>

### Train from scratch

Review the [source terms, citations and download instructions](docs/data.md) first. Use a POSIX shell, keep the same shell open and stop if any command fails. If the project already has a populated `.venv`, activate it with `. .venv/bin/activate` and skip the installation commands. For a new environment, substitute your Python 3.13 executable if it has another name.

```bash
python3.13 -m venv .venv
. .venv/bin/activate
```

The reference environment used `uv` with CPython 3.13.13. If you already use `uv`, you can create the environment with `uv venv --python 3.13.13 .venv`, activate it as above and use `uv pip` in place of `python -m pip`. The reference environment has no separate `pip` module. Check its installed packages with `uv --offline pip check --python .venv/bin/python`.

**Small CPU experiment.** Start here for a standalone introduction to the [logistic model](examples/baseline.py). It needs NumPy, SciPy, scikit-learn and a 3.96 GB ICBHI download. Add `--validation-only` to the last command to stop before reading any test recording.

```bash
python -m pip install -c requirements.txt numpy scipy scikit-learn
python -m unittest tests.test_baseline
python -m wheeze.fetch
python -m examples.baseline
```

Look for `split.final_shared_patients` equal to zero. The [reference baseline](reports/metrics.json) found 276 of 606 wheezing cycles and made 451 false calls. Its precision was 37.96%, recall 45.54% and accuracy 72.82%.

**Optional CPU experiment.** [Add another person's breathing sound](docs/background-check.md) to investigate how background noise affects a fixed detector. This uses only the 77 training patients. Mixing recordings removed 23 false calls on balance but also hid 77 of 573 original detections, so we stopped before training on the mixtures.

**Full experiment.** This can run without the CPU experiment. Allow about 10 GB of disk space on macOS for the environment, archives and extraction. PyTorch packages for Linux can require substantially more space. Automatic HF_Lung_V1 extraction uses `bsdtar`. See the [manual steps](docs/data.md#downloads-and-recovery) for other 7z readers.

```bash
python -m pip install -r requirements.txt
python -m unittest discover
python -m wheeze.fetch
python -m wheeze.events
python -m wheeze.fetch_hf
python -m wheeze.fetch_spr
```

After the downloads above, choose the [ICBHI precision follow-up](docs/challenge-results.md#reproduce-this-comparison), the [later SPRSound comparison](docs/replication-results.md#reproduce-the-comparison) or the timed model below. The [SMART-Ped phone study](docs/smartped-results.md#reproduce-this-study) has a separate CPU-only workflow.

#### Rebuild the timed model

**Select the model using training patients.** The reference run used Python 3.13.13, Apple Silicon, PyTorch MPS and four CPU threads. The original nested training run took about 2 hours 16 minutes, then evaluation including refitting took 31 minutes. Peak memory usage reached about 17 GB. Other machines can differ substantially. Change the first line to `device=cpu` or `device=cuda` for another platform. Use the same device for both stages. Always pass `--output-dir` when writing results. The default directory is `reports/` and a new run there would replace the reference files.

```bash
device=mps
mkdir -p runs
out=$(mktemp -d runs/reproduction.XXXXXX)
python -m wheeze.confirm --device "$device" --stress-test --output-dir "$out"
python -m examples.freeze_plan "$out/confirmation_stress.json" \
  > "$out/confirmation_plan.json" 2> "$out/evaluation-args.txt"
cat "$out/evaluation-args.txt"
```

The training stage chooses cutoffs and repeats selection in five outer patient folds. It checks the ICBHI ZIP without decoding any test recording. The last two commands save the plan and show its hash and the training selection hash. Keep this record before acquiring the SPRSound test files.

**For an exact replay**, both comparisons below must match. We check the nested results separately because they do not determine the plan. For an independent run in another environment, use your own generated hashes and skip both sets of exact comparisons. Different versions, devices or platforms can change the plan and numerical results.

```bash
cmp reports/confirmation_plan.json "$out/confirmation_plan.json"
cmp reports/confirmation_stress.json "$out/confirmation_stress.json"
```

**Evaluate on the two test cohorts.** Read both saved values into the shell. The evaluation retrains and checks the hashes before it opens either test cohort for scoring. If a check fails, investigate what changed before evaluating. The commands write `confirmation.json` and `confirmation.svg` in the new directory.

```bash
read -r plan_flag plan_hash selection_flag selection_hash < "$out/evaluation-args.txt"
python -m wheeze.fetch_spr --inter
python -m wheeze.confirm --device "$device" --output-dir "$out" \
  --expect-plan "$plan_hash" --expect-selection "$selection_hash"
```

**For an exact replay**, verify the predictions against the reference fingerprints and compare the reports and figure byte for byte.

```bash
python -m examples.verify_confirmation --report-dir "$out"
cmp reports/confirmation.json "$out/confirmation.json"
cmp reports/confirmation.svg "$out/confirmation.svg"
```

For a faster training check without nested refits, run `python -m wheeze.confirm --device "$device" --validation-only > "$out/training.json"` after creating the output directory. The source archive excludes recordings, individual annotations, patient identifiers, weights, the environment and local runs.

[Follow-up reproduction](docs/challenge-results.md#reproduce-this-comparison) · [Data checks and recovery](docs/data.md) · [Model details](docs/confirmation.md) · [Evaluation plan](docs/confirmation-plan.md) · [Earlier results and reproduction](docs/transfer-results.md)

## License

The code is available under the [MIT License](LICENSE). The datasets are not included and keep [their own terms](docs/data.md#attribution-and-terms).
