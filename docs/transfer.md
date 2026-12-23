# Can training on a second collection reduce false alarms?

The previous [ICBHI-only model](model.md) made 426 false alarms on 2,873 test cycles. One recorder, the Littmann 3200, accounted for 331 of them. Only one of the 77 ICBHI training patients used this recorder. The new experiment adds labeled stethoscope audio from another source and checks for persistent tones in the recording background.

This is a test of an acoustic annotation. Wheezing alone cannot establish a diagnosis. The target remains the original ICBHI wheeze flag for each expert-segmented cycle, including cycles with crackles.

## What counts as success?

The [previous primary cutoff](../reports/metrics.json) detected 373 of 606 wheezing cycles, made 426 false alarms and classified 2,214 cycles correctly. The [new strict cutoff](../wheeze/goal.py) must meet all three conditions at once.

| Metric | Test on the same 2,873 cycles |
|---|---|
| Pooled wheeze precision | At least one true positive and zero false positives |
| Recall | More than 373 true positives |
| Accuracy | More than 2,214 correct classifications |

At zero false positives, 374 detections would satisfy all three. The earlier 99% objective allows three false alarms at 374 detections. The code checks integer counts before rounding. A cutoff with no positive predictions has undefined precision. No cycle, patient or recorder is removed from the denominator.

The higher-recall **primary** cutoff and the **99% rule** answer separate questions. The model scores every cycle once, and each available cutoff turns the same scores into a separate set of decisions. A more selective threshold can still lower precision if the highest scores include mistakes.

## Two sources with different labels

The [ICBHI loader](../wheeze/data.py) gives test precedence to any patient with a test recording. The published recording list places two patients in both partitions. Moving their 13 training recordings to test leaves 77 training and 49 test patients with no overlap. All 6,898 annotated cycles remain. This is a modified split and a binary task, so official four-class challenge scores are not comparable.

[HF_Lung_V1](https://gitlab.com/techsupportHF/HF_Lung_V1) provides event intervals on 15-second clips. We use only the 3,254 `steth_` recordings in its public training archive. They come from a different collection in Taiwan. Both collections used a 3M Littmann 3200. Recording conditions, populations and annotation conventions still differ. See [Hsu et al., “Sound recording” and Table 2](https://doi.org/10.1371/journal.pone.0254134).

- The [fetcher](../wheeze/fetch_hf.py) pins a GitLab revision and verifies every volume, the joined archive and a manifest covering all 6,508 stethoscope files. A pre-extracted copy needs the matching manifest.
- The [loader](../wheeze/auxiliary.py) groups clips by the randomly shifted date in the filename, following the [source guidance](https://gitlab.com/techsupportHF/HF_Lung_V1/-/blob/2a77d37230b1673d332645e6c6afeea29900bcf9/README.md). If the first eight hexadecimal digits of the date's SHA-256 digest represent an integer divisible by five, the date is reserved. That leaves 2,777 fitting clips on 95 dates and 477 reserved clips on 23 dates. The source lacks patient IDs. Dates cannot guarantee patient independence. Distinct collection sites suggest separate cohorts, but we cannot verify identity across datasets.
- The reserved clips helped compare model designs on familiar equipment in a different recording environment. Those exploratory checks included fixed three-second windows. The final pipeline excludes the reserved dates from fitting and threshold selection. We make no claim of an independent evaluation on HF_Lung_V1.
- Use a seeded permutation of 1.5, 2, 2.5, 3.5, 3 and 2.5 seconds per recording, in sorted manifest order (NumPy seed 943). The six nonoverlapping windows cover the full clip. Boundaries are independent of event labels.
- Mark 10 ms frames covered by a `Wheeze` interval. A window with at least ten marked frames is positive, even if the frames are separated. Zero marked frames is negative. Rhonchi and stridor alone do not count. The remaining 80 short overlaps are skipped **only in auxiliary fitting**. Training uses 16,582 auxiliary windows, including 2,834 positives.
- [Hsu et al., “Data labeling”](https://doi.org/10.1371/journal.pone.0254134) describe one annotator per clip. A 100 ms overlap rule is a modeling choice. These windows are never counted as ICBHI validation or test cycles.

## How the model changes

The [original three branches](model.md) still train exclusively on the ICBHI portion of each fit. They provide the reference prediction as well as three inputs to the new ensemble. A [fourth branch](../wheeze/joint.py) uses the same compressed spectrogram and convolutional architecture as the original compressed branch. Each batch of up to 96 ICBHI cycles receives 48 independently sampled auxiliary windows with replacement. Only the fitting dates can enter these batches. The optimizer, seed, 12 epochs, snapshot averaging and time reversal follow the compressed model's recipe.

The [new score](../wheeze/evidence.py) uses the following steps.

1. Blend 60% of the original cycle score with 40% of the joint network score multiplied by 1.35. The scale factor accounts for different ranges of the two scores.
2. Within the inferred session, estimate how high the weakest responses are with a smoothed minimum. Subtract up to 1.5 score units before applying the [original context pooling](model.md#combining-evidence).
3. Reduce scores based mainly on other breaths when local evidence is weak. Compare the cycle with its own recording and any synchronized microphones.
4. Estimate narrow tones in the quieter half of each recording using 128 ms windows every 20 ms. The estimate measures how often peaks between 350 and 1,150 Hz rise above both nearby frequencies and the background at that frequency. Discount persistent background and sustained disagreement between the two compressed networks.
5. Limit the contextual score to two units above the weakest of the four scaled local scores. Then add support from other cycles in the same session. Both the target and its peers contribute in proportion to the strength of their weakest view. A single isolated cycle earns no extra support.

For cycle *i*, let *mᵢ* be the minimum of its four local scores, with the joint branch scaled by 1.35. Let *sᵢ* be the result of step 4. Define the support weight *uᵢ* as `sigmoid(2 × (mᵢ − 1))`. The final score is

```text
min(sᵢ, mᵢ + 2) + 1.5 × clip((sᵢ − 0.5) / 1.5, 0, 1) × log(1 + uᵢ × Σⱼ≠ᵢ uⱼ)
```

The sum includes every other site and breath in the same inferred session. Its logarithm limits how quickly the contribution grows. A session with more recordings can still produce a higher score. The simultaneous pooling in steps 2 and 3 applies only to multichannel recordings with exactly matching start and end times. A matching breath can have different flags at different chest sites.

The fitted models see no patient ID, diagnosis, demographics or recorder name. The recording key determines which cycles can share acoustic evidence. Sessions group recordings by patient, recording index, acquisition mode and device. This is a proxy and can be wrong. Evaluation needs complete recording groups and expert boundaries. Scores are uncalibrated. The weights, limits and background rules are empirical development choices, with no medical interpretation.

## Selection on training patients

For every assignment below, [cross-fitting](../wheeze/validation.py) scores all 4,025 training cycles. The models scoring a cycle have never trained on that patient. The five rows are repeated predictions on the **same 77 patients**.

| Assignment | Which patients are excluded from each fit? |
|---|---|
| Grouped | One of five groups balanced by positive and negative cycle counts |
| ICBHI recorder | Every ICBHI patient who used the excluded recorder, including their cycles on other equipment |
| Shuffled 42 and 617 | One of five stratified patient groups under each of two fixed seeds |
| Tone | One of five groups ordered by patient median strength of sustained tones |

The [tone check](../wheeze/calibration.py) uses the average of three smoothed contrast summaries, one from each periodicity feature bank. It groups equal patient medians together and approximates equal cycle counts. It uses no labels to order patients.

The joint network still receives HF_Lung_V1 fitting windows when ICBHI Littmann users are excluded. The recorder check therefore measures transfer across ICBHI patients and equipment in the presence of external training. It cannot establish performance on a device absent from both sources.

A single numerical cutoff must work on every assignment. The [selector](../wheeze/calibration.py) searches the union of observed scores. Ties enter together under `score >= cutoff`.

| Cutoff | Eligibility on each complete assignment | Objective |
|---|---|---|
| Primary | At least 80% pooled recall, 60% mean patient recall and 78% accuracy, plus at least 60% recall and 75% accuracy in each original grouped fold | Maximize the smallest precision, then the smallest pooled recall |
| 99% rule | At least one true positive and at least 99% precision | Maximize the smallest recall |
| Strict | At least 100 true positives with complete sessions and zero false positives even if one other recording is missing | Maximize the smallest pooled recall on complete sessions |

Mean patient recall gives every patient with a wheeze equal weight, regardless of how many annotated cycles they contributed. Remaining ties favor the highest cutoff. Infeasible rules are marked unavailable. The 100-call requirement avoids choosing a rule from just a few examples. Correlation among cycles means even 100 correct calls may provide very little independent evidence. The original model's primary cutoff is selected separately under its [original protocol](protocol.md).

For the strict check, recompute each training score after omitting each other recording in its session, one file at a time. Keep the target recording intact. The acoustic model outputs and quiet rates for all retained recordings stay fixed. Reject a cutoff if any training negative reaches it in the complete session or under any single omission. The real test uses complete sessions for every cutoff. Neither the omission check nor the mean patient criterion uses evaluation labels.

The [nested check](../wheeze/transfer_validation.py) repeats all selection steps without each of the five outer patient groups. Only the other four groups can affect that group's cutoffs. An unavailable inner cutoff counts every cycle in the excluded group as predicted negative. The report records which groups this affects. The nested procedure measures cutoff selection after earlier model development on these same patients.

A separate sensitivity analysis omits each training patient from strict cutoff selection in turn, holding the model outputs fixed. That patient's data can still have affected the predictions for other patients. This is a check for dependence on an influential patient. It cannot substitute for nested refitting.

## What the evaluation can establish

The [evaluation](../wheeze/transfer.py) checks the selection fingerprint before any test recording is opened when `--expect-selection` is supplied. The fingerprint covers the cutoffs, summaries of the original model, grouped fold counts and hashes of all five ordered training score vectors and their bounds under missing recordings. Refit all branches on the full training partition, then score every test cycle using only the audio and its recording context. The original comparison counts remain fixed if a different machine produces a slightly different fit.

The [metrics](../wheeze/metrics.py) pool cycles across patients. The report also shows per-recorder counts, mean recall among patients with a wheeze, how many patients have any correct detection and how concentrated the true positives are. Micro precision across both labels equals accuracy. Macro precision gives the two classes equal weight. The wheeze target uses positive-class precision.

After scoring, the microphone audit separates cycles without an exact match, groups with identical flags and groups where only some sites carry a wheeze flag. These categories partition the cycles. A patient can contribute to several categories. Their reference flags never enter inference.

After the ICBHI evaluation is complete, a [development check](../wheeze/development.py) applies the same fit and cutoffs to the 477 reserved HF_Lung_V1 recordings. Each recording is its own session. Its five consecutive three-second windows provide context. All five are scored before excluding ambiguous windows with 1–9 marked frames from these auxiliary metrics. The report also applies the training-selected strict cutoff for a version without the final session support term. This comparison uses a different label definition and cannot be pooled with the ICBHI results.

Each of 2,000 bootstrap draws resamples 49 patients with replacement, keeping every cycle of each draw. Both models use identical draws for paired changes. The intervals use percentiles 2.5 and 97.5. Draws with only one class are omitted. Undefined precision is omitted only from statistics requiring it, and the report gives the number of usable draws. A bootstrap cannot invent an unseen false alarm. A 100% estimate with a 100–100% interval would not certify perfect future precision.

After scoring, a [ranking check](../wheeze/goal.py) counts how many true positives precede the first false positive and checks whether **any** threshold on this ranking would permit both improvements at 99% or 100% precision. It returns no threshold. These are retrospective descriptions of the observed test labels and scores.

The ICBHI-only test results were already known and motivated the focus on recorder shift. We used training patients and exploratory external audio for model development. This reused benchmark cannot give an independent estimate of a design selected with prior knowledge of its weaknesses. The intervals omit model search, training variability and future population or equipment changes.

## Sources

- Rocha BM et al. (2019). [An open access database for the evaluation of respiratory sound classification algorithms](https://doi.org/10.1088/1361-6579/ab03ea). *Physiological Measurement*, 40, 035001. [Research access and terms](https://bhichallenge.med.auth.gr/ICBHI_2017_Challenge).
- Hsu FS et al. (2021). [Benchmarking of eight recurrent neural network variants for breath phase and adventitious sound detection on a self-developed open-access lung sound database—HF_Lung_V1](https://doi.org/10.1371/journal.pone.0254134). *PLOS ONE*, 16, e0254134.
- Heroic-Faith Medical Science Co. Ltd. [HF_Lung_V1](https://gitlab.com/techsupportHF/HF_Lung_V1/-/tree/2a77d37230b1673d332645e6c6afeea29900bcf9), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Source recordings include contributions from the Taiwan Society of Emergency and Critical Care Medicine. The experiment segments clips, derives binary targets and computes spectrograms locally. This repository includes no original recordings or event label files.
