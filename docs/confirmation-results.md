# What the detector found and missed

[Overview](../README.md) · [Evaluation plan](confirmation-plan.md) · [Model](confirmation.md) · [Saved measurements](../reports/confirmation.json) · [Nested training checks](../reports/confirmation_stress.json)

The unit on ICBHI is a breathing cycle at one recording site. On SPRSound it is an annotated event. Neither outcome identifies a disease. All observations count, including when an acoustic check rejects a detection. Each rule makes a binary decision on the entire cohort.

## ICBHI test patients

The [patient split](data.md#what-each-source-contributes) contains 606 wheezing cycles among 2,873 test cycles (21.1%) from 49 patients. Twenty-six patients had at least one wheezing cycle. **No ICBHI rule reached 99% or 100% wheeze precision.** The primary rule correctly classified 2,281 cycles. Transfer got 2,253 correct and a constant negative prediction would get 2,267.

The timed primary score ranked wheezes better overall. Average precision rose from 0.440 for transfer to 0.509, and area under the ROC curve from 0.806 to 0.827. Average precision summarizes the precision–recall curve across thresholds. It differs from precision at the chosen cutoff. Grouped training predictions had average precision 0.899, much higher than the test result. The stricter rules add acoustic checks to the primary decision and have no separate ranking.

| Rule | TP | FP | FN | TN | Balanced accuracy | Specificity | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Transfer | 430 | 444 | 176 | 1,823 | 75.7% | 80.41% | 0.581 |
| Primary | 424 | 410 | 182 | 1,857 | 75.9% | 81.91% | 0.589 |
| Confirmed | 11 | 30 | 595 | 2,237 | 50.2% | 98.68% | 0.034 |
| Strict | 10 | 28 | 596 | 2,239 | 50.2% | 98.76% | 0.031 |

TP means a correctly detected wheeze, FP a false alarm, FN a missed wheeze and TN a correct negative. Precision is TP divided by all calls. Recall is TP divided by all labeled wheezes. Specificity is TN divided by all labeled negatives. F1 is the harmonic mean of precision and recall. Balanced accuracy weights recall and specificity equally.

### How large was the change?

The intervals in parentheses come from resampling the 49 patients 2,000 times, with all of each patient's cycles together. We used the same draws for each model. The paired change compares the timed primary rule with the transfer primary rule. Each difference is computed before rounding.

| Rule | Accuracy | Recall | Wheeze precision | Draws with calls |
| --- | ---: | ---: | ---: | ---: |
| Transfer | 78.4% (70.4% to 85.1%) | 71.0% (59.7% to 81.1%) | 49.2% (34.2% to 63.6%) | 2,000 |
| Primary | 79.4% (72.1% to 85.5%) | 70.0% (58.6% to 80.4%) | 50.8% (35.7% to 64.7%) | 2,000 |
| Confirmed | 78.2% (70.5% to 85.3%) | 1.8% (0.2% to 3.7%) | 26.8% (2.4% to 68.6%) | 2,000 |
| Strict | 78.3% (70.5% to 85.3%) | 1.7% (0.2% to 3.5%) | 26.3% (2.4% to 69.5%) | 2,000 |

| Metric | Change in points | Paired 95% interval |
| --- | ---: | ---: |
| Accuracy | +0.97 | +0.12 to +2.32 |
| Wheeze recall | −0.99 | −2.11 to +0.00 |
| Wheeze precision | +1.64 | +0.40 to +2.82 |
| Specificity | +1.50 | +0.38 to +3.17 |
| Balanced accuracy | +0.25 | −0.43 to +1.05 |

The primary rule gained four true detections but lost ten. It added five false alarms and removed 39. **That works out to 28 extra correct cycles and six fewer wheezes detected.** The paired interval for recall ranges from a loss of 2.11 points to no change. Both the accuracy and precision intervals for the change lie above zero on this benchmark.

The strict rule retained 10 of the previous strict gate's 44 true calls and 28 of its 92 false calls. Its precision fell from 32.35% to 26.32%. A more demanding acoustic test can remove a larger fraction of the true calls than of the false ones.

Intervals describe differences in patient mix. They omit uncertainty from training, model selection, annotation practice and new sites. They can be too narrow when very few patients contribute calls or errors. We omit draws with no calls when calculating a precision interval and suppress that interval at observed precision zero or one. Resampling a set without a false alarm cannot generate one. All intervals for metrics affected by false alarms share this limitation, including paired changes. A constant specificity interval in the JSON reflects the resampling procedure.

### How many people contributed?

Each ICBHI patient with at least one wheezing cycle contributes equally to mean patient recall. A completely missed patient has zero recall. A person can have both true and false calls. Only people with wheezing cycles can count as missed entirely.

| Rule | Patients called | With a TP | With an FP | Missed entirely | Most TP for one patient | Mean patient recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Transfer | 26 | 22 | 24 | 4 | 64 | 63.6% |
| Primary | 26 | 21 | 24 | 5 | 62 | 58.4% |
| Confirmed | 10 | 4 | 6 | 22 | 7 | 0.8% |
| Strict | 10 | 4 | 6 | 22 | 7 | 0.6% |

The patients contributed between 7 and 208 cycles each, with a median of 46. Five people contributed 309 of the 606 wheezes. The primary rule's pooled recall was 70.0%, but its mean across wheezing patients was 58.4%. Transfer found at least one wheeze in 22 of 26 people, compared with 21 for primary. One person accounted for seven of the ten true strict calls. The other six people with strict calls and no true detection accounted for all 28 false alarms.

<details>
<summary>Patient-level uncertainty and the meaning of overall precision</summary>

Each count shows how many people had **at least one false call**. The first denominator counts people with at least one call. The second includes everyone. Beside each count is a one-sided 95% exact binomial upper limit for that patient proportion. With zero observed failures among *n* patients the limit is `1 − 0.05^(1/n)`. This assumes independent patients with a common risk and a rule fixed independently of them. Earlier ICBHI results informed model design, so the limits here are descriptive. Neither bound measures the probability that a single wheeze call is correct.

| Rule | Among patients called | 95% upper limit | Among all patients | 95% upper limit |
| --- | ---: | ---: | ---: | ---: |
| Transfer | 24 of 26 | 98.6% | 24 of 49 | 61.5% |
| Primary | 24 of 26 | 98.6% | 24 of 49 | 61.5% |
| Confirmed | 6 of 10 | 85.0% | 6 of 49 | 22.7% |
| Strict | 6 of 10 | 85.0% | 6 of 49 | 22.7% |

How informative could a perfect run be? Only 26 test patients had a wheeze. A rule making zero false calls could therefore call at most 26 patients. Even at that maximum, the upper limit on the share of called patients with a false alarm would be 10.9%. Under the same assumptions it would take at least 299 independent patients with calls and zero false alarms for this limit to fall below 1%. This calculation concerns people with any false alarm. It gives no lower bound on precision per cycle.

For binary predictions on all examples, micro precision across both labels equals accuracy. Macro precision averages wheeze precision and precision for the negative class equally. The weighted version weights the two by their true class sizes. The precision target here refers to the wheeze class only.

| Rule | Wheeze precision | Micro | Macro | Weighted by class size |
| --- | ---: | ---: | ---: | ---: |
| Transfer | 49.2% | 78.4% | 70.2% | 82.3% |
| Primary | 50.8% | 79.4% | 71.0% | 82.6% |
| Confirmed | 26.8% | 78.2% | 52.9% | 68.0% |
| Strict | 26.3% | 78.3% | 52.6% | 67.9% |

</details>

### Where did errors occur?

Each pair in the last three columns gives **true positives / false positives**. Each table partitions the same cycles. Patient counts can overlap across rows.

| Recorder | Patients | Positive | Negative | Primary | Confirmed | Strict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AKGC417L | 16 | 402 | 1503 | 266 / 114 | 9 / 0 | 9 / 0 |
| Litt3200 | 10 | 117 | 357 | 108 / 272 | 2 / 30 | 1 / 28 |
| Meditron | 24 | 87 | 407 | 50 / 24 | 0 / 0 | 0 / 0 |

On the Littmann 3200 (Litt3200), the primary rule gained 29 correct classifications relative to transfer. It still flagged 272 of 357 negatives, a 76.2% false-positive rate. The net change was zero on AKGC417L and minus one on Meditron. The 28 strict false calls all came from Litt3200. These differences mix equipment, patient and recording effects. The data cannot isolate which caused them.

| Crackle annotation | Patients | Positive | Negative | Primary | Confirmed | Strict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Without crackles | 49 | 400 | 1589 | 281 / 366 | 6 / 27 | 5 / 25 |
| With crackles | 31 | 206 | 678 | 143 / 44 | 5 / 3 | 5 / 3 |

Primary recall was 70.2% for wheezes alone and 69.4% with crackles. False calls occurred on 23.0% of cycles with neither label and 6.5% of crackle-only cycles.

| Microphone availability | Patients | Positive | Negative | Primary | Confirmed | Strict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unpaired | 42 | 237 | 1018 | 166 / 318 | 2 / 30 | 1 / 28 |
| Aligned, same label | 15 | 110 | 943 | 85 / 12 | 3 / 0 | 3 / 0 |
| Aligned, conflicting labels | 12 | 259 | 306 | 173 / 80 | 6 / 0 | 6 / 0 |

Unpaired includes single-channel recordings and any interval lacking an exact match at another site. Aligned groups have the same session and interval boundaries. A conflicting group has different expert wheeze labels across sites. The detector uses only the recordings and their geometry. These labels are used to describe the errors afterward.

The earlier transfer strict calls had already shown 13 correct and zero false calls among aligned cycles, against 31 correct and 92 false calls elsewhere. The [plan](confirmation-plan.md#what-was-known-before-this-comparison) records how this influenced the new design. Here, nine strict calls in aligned cycles were correct and none were false. That subgroup is a retrospective observation. The full rule allows confirmation via a second harmonic even without a partner. All 28 strict false calls took this path.

### Could we give every microphone the same answer?

**Doing so would rule out the joint goal, even with perfect knowledge of the labels.** In 100 aligned groups one site has a wheeze annotation and another does not. These groups contain 259 of the 606 positives. One shared decision per group guarantees at least 100 mistakes, so accuracy could be at most 96.52%. With zero false calls, every mixed group must be called negative. This leaves at most **347 detections**, or **57.26% recall**. Improving on transfer takes 431.

No multichannel session in the test directory has more than seven recording sites. Each mixed group therefore contains at most six positives. Calling a whole mixed group positive costs at least one false alarm. With *f* false alarms we could detect at most `347 + 6f` wheezes. Precision of at least 99% requires at least `99f` detections, so at most three false alarms and 365 detections are possible together. Reaching 431 instead requires at least 14 false alarms. Even the optimistic ratio `(347 + 6f) / (347 + 7f)` declines as *f* grows, giving an upper bound of **96.85% precision** at improved recall.

The actual models use **site-specific decisions**. They can share evidence and still give different answers to microphones recording the same breath. To reach the joint goal they would have to distinguish sites in at least 14 of the 100 mixed groups. These are retrospective bounds on a particular strategy. They supply no estimate of achievable precision for a new model.

Run `python3 -m examples.group_bounds` to [check the arithmetic](../examples/group_bounds.py) using the saved counts. After the [CPU setup](../README.md#train-from-scratch), add `--data-dir data` to verify the seven-site limit against the ZIP directory. It hashes the ZIP and reads the directory without opening any recording or annotation file.

## Could a different cutoff meet all three goals?

**A cutoff on the primary score could not do it.** Increasing recall over the transfer reference requires at least 431 detections. In hindsight, the highest precision of a threshold that improved both accuracy and recall was 50.71% (431 true calls and 419 false calls). At either 99% or 100% precision the ranking allowed just one detection, for 0.17% recall. These are limits on the ranking, not observed performance of a new model.

**Combining all five scores still leaves a large gap.** With no false calls, any nondecreasing rule over the five decision inputs could find at most 13 of 606 positives (2.15% recall). The cap remains 13 at 99% precision. One false call would require at least 99 true detections, yet with a budget of one false call the bound is only 16. With up to six false calls the bound rises to 34, and seven would require more positives than exist.

The same analysis gives a lower bound of 498 classification errors. **Matching transfer's recall** requires at least 430 hits, so at most 606 − 430 = 176 errors could be missed wheezes. At least 498 − 176 = **322 errors must be false calls**. **Improving recall** requires at least 431 hits, where the published bound is stronger at 379 false calls. Neither lower bound is known to be attainable. Across all budgets the upper bound on precision with both accuracy and recall improvements is **53.21%**. These results apply only to the five fixed scores on these examples.

The [offline check](../examples/retained_recall.py) uses those published aggregates and the paired changes. Finding an equal number of wheezes can still mean losing some original detections. Of the 430 found by transfer, timed primary kept 420. It gained four others and missed ten that transfer found.

The second calculation asks what could be achieved by any rule that never retracts a positive when one score rises and the others stay fixed. For a wheezing cycle, a negative scoring at least as highly on every input would necessarily be called as well. This gives an exact upper limit at zero false alarms and possibly loose limits at higher budgets. The [derivation](confirmation-plan.md#can-threshold-changes-or-reweighting-meet-the-joint-goal) and [implementation](../wheeze/ordering.py) describe the five inputs and how ties are counted. These retrospective checks selected no new threshold. They cannot rule out better measurements or different models.

## A separate test on SPRSound

We used the 2022 inter-subject test from the same collection used to train the timed network. The training list had 251 children, of whom 243 contributed events. The test list had 41 different children. All 355 test files passed the content checks. Of those, 347 supplied 1,429 annotated events and eight had empty event lists. Empty files and unannotated gaps supply no test observations. The 306 wheezing events came from 13 children. Test prevalence was 21.4%, compared with 7.2% for training.

**Primary** found 223 of 306 wheezes, made 37 false calls, and reached all 13 children with a wheeze. It scored 85.77% precision, 72.88% recall and 91.60% accuracy. Average precision was 0.809 and ROC AUC was 0.909.

**Strict** made two correct calls in two children and zero false calls. That is 100% observed precision on just **two calls**, with 0.65% recall and 304 misses. It missed every wheeze in 11 of the 13 children. The one-sided 95% upper limit on the fraction of called children with any false alarm is 77.6%. This small sample cannot establish reliable precision. The event result does not satisfy the ICBHI target.

| Rule | TP | FP | FN | TN | Balanced accuracy | Specificity | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Primary | 223 | 37 | 83 | 1,086 | 84.8% | 96.71% | 0.788 |
| Strict | 2 | 0 | 304 | 1,123 | 50.3% | 100.00% | 0.013 |

| Rule | Accuracy | Recall | Wheeze precision | Draws with calls |
| --- | ---: | ---: | ---: | ---: |
| Primary | 91.6% (84.7% to 96.2%) | 72.9% (45.3% to 90.0%) | 85.8% (65.9% to 92.6%) | 2,000 |
| Strict | 78.7% (67.7% to 91.6%) | 0.7% (0.0% to 1.9%) | 100.0% (no interval) | 1,730 |

| Rule | Patients called | With a TP | With an FP | Missed entirely | Most TP for one patient | Mean patient recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Primary | 23 | 13 | 19 | 0 | 78 | 83.9% |
| Strict | 2 | 2 | 0 | 11 | 1 | 1.4% |

| Label | Events | Primary calls | Strict calls |
| --- | ---: | ---: | ---: |
| Wheeze | 305 | 222 | 2 |
| Wheeze+Crackle | 1 | 1 | 0 |
| Coarse Crackle | 3 | 0 | 0 |
| Fine Crackle | 80 | 6 | 0 |
| Normal | 1040 | 31 | 0 |

One child contributed 78 of 223 true primary calls. Children contributed between 1 and 196 events, with a median of 26. Only 3.3% of negative events were flagged by primary, yet 19 of 41 children had at least one false call. Strict made no call in 270 of the 2,000 patient resamples. No Rhonchi or Stridor events were present in the test annotations, and there was only one Wheeze+Crackle event. Performance on these sounds remains uncertain.

The [timed network](confirmation.md#why-the-sprsound-check-is-separate) uses expert event boundaries, and an event's duration can itself be informative. That differs from the ICBHI task, which uses a breathing cycle. Training and test patients come from the same SPRSound collection. This is a test of new patients within that collection, with no test of new hospitals or continuous recording streams.

<details>
<summary>Patient-level false calls and precision across labels on SPRSound</summary>

The denominators count children with calls and all children with annotated events, respectively. Counts show children with at least one false call. The upper limits concern similar patients from this source under the same sampling assumptions used above.

| Rule | Among patients called | 95% upper limit | Among all patients | 95% upper limit |
| --- | ---: | ---: | ---: | ---: |
| Primary | 19 of 23 | 93.8% | 19 of 41 | 60.2% |
| Strict | 0 of 2 | 77.6% | 0 of 41 | 7.0% |

| Rule | Wheeze precision | Micro | Macro | Weighted by class size |
| --- | ---: | ---: | ---: | ---: |
| Primary | 85.8% | 91.6% | 89.3% | 91.4% |
| Strict | 100.0% | 78.7% | 89.3% | 83.3% |

</details>

## What changed between training and testing?

The [training report](../reports/confirmation_stress.json) covers 4,025 ICBHI training cycles, including 786 positives from 38 patients. Each pair gives **true positives / false positives**. All rows reuse the same patients, so counts across rows cannot be added.

| Training check | Transfer | Primary | Confirmed | Strict |
| --- | ---: | ---: | ---: | ---: |
| Grouped patients | 653 / 136 | 656 / 124 | 120 / 0 | 74 / 0 |
| Recorder | 644 / 126 | 647 / 124 | 105 / 0 | 44 / 0 |
| Shuffle 42 | 654 / 131 | 657 / 129 | 119 / 0 | 75 / 0 |
| Shuffle 617 | 655 / 142 | 661 / 128 | 134 / 0 | 84 / 0 |
| Tone strength | 655 / 148 | 664 / 136 | 116 / 0 | 64 / 0 |
| **Nested total** | 665 / 170 | 672 / 153 | 120 / 0 | 44 / 0 |

The first five rows show calibration. Predictions come from models trained without the scored patient, but the background fit and thresholds use the training predictions. The last row pools five outer folds. For each fold the entire second stage and threshold selection exclude the evaluated patients. If a fold cannot select a cutoff it contributes zero positive calls and every missed positive. These folds cannot evaluate design choices made while exploring the training patients.

The [earlier strict transfer rule](transfer-results.md) had 85 true positives and no false alarms in its nested check, then 44 true positives and 92 false alarms on test. The Littmann 3200 appears for one training patient and ten test patients. Its recordings contain eight negative training cycles and 357 negative test cycles. Of the earlier 92 false alarms, 78 came from this recorder.

The primary rule gained seven detections and made 17 fewer false calls in the nested check. Accuracy rose by 0.60 percentage points and recall by 0.89 points. Both improved together in only two folds. Despite fewer false calls in total, the number of people receiving at least one false call rose from 27 to 29. Patient-average recall was 67.4%, compared with 85.5% across cycles.

Confirmed found 120 of 786 wheezes in eight people. Strict found 44 in four people. Neither made a false call here. Two of five outer folds could not select a strict transfer cutoff. Those folds accounted for 314 wheezes, all counted as missed by strict. On SPRSound the nested strict rule made four false calls in 24 calls. All four came from one child. Its training cutoff had required zero false calls in every calibration assignment.

On the five ICBHI calibration assignments, a rule that only increases its willingness to call a wheeze as any of the five scores rise could detect at most 303 to 359 of 786 wheezes at zero false alarms. Beating transfer recall would require at least 104 to 106 false alarms, depending on the assignment.

### Did the evidence occur during a labeled wheeze?

For each nested true positive in the two confirmation rules, choose the strongest qualifying time cell before looking at event times. Compare its overlap with the supplied wheeze times and with a circular shift by half the real cells of that cycle. A single positive sample suffices for any overlap. Full coverage requires the entire cell.

| Rule | Without timing | With timing | Any overlap | Fully covered | Half-cycle shift | Mean over all shifts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Confirmed | 18 | 102 | 96 | 94 | 27 | 42.0 |
| Strict | 9 | 35 | 30 | 29 | 3 | 8.4 |

For strict, the strongest center overlapped a labeled wheeze in 30 of 35 timed detections. Separately, in 30 of **all 44** strict detections the strongest center needed the first or last real cell to supply a low flanking score. Padding can influence that cell. This count is an upper bound on how many calls could disappear without those edge cells because a different center might still qualify.

A disagreement between the two annotation sources disables timing supervision for that sound in the whole file. Timing is unavailable for 310 training cycles across 41 recordings. All their binary labels still count. The last column gives the expected overlap count if a real cell were chosen uniformly within each timed hit. Broad annotations make overlap more likely. Neither comparison establishes which sound caused the decision.

## Interference checks

Each entry lists the number of calls by **transfer / primary / confirmed / strict**. The single-site group is a separate copy of one site from each pair. The same simulated backgrounds recur at different levels. Paired-site counts include both channels. These generated examples have no clinical labels. The counts show when a model reacts to other sounds.

| Addition | Level | Single site (30) | Paired sites (60) |
| --- | ---: | ---: | ---: |
| None | — | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| Breath-like noise | −6 dB | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| Breath-like noise | 0 dB | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| Fan | −6 dB | 0 / 14 / 0 / 0 | 8 / 27 / 0 / 0 |
| Fan | 0 dB | 7 / 30 / 0 / 0 | 15 / 60 / 0 / 0 |
| Voiced harmonics | −6 dB | 5 / 5 / 0 / 0 | 21 / 20 / 0 / 0 |
| Voiced harmonics | 0 dB | 22 / 27 / 0 / 0 | 37 / 45 / 0 / 0 |
| Drifting tone | −6 dB | 12 / 22 / 0 / 0 | 30 / 39 / 0 / 0 |
| Drifting tone | 0 dB | 30 / 30 / 0 / 0 | 60 / 60 / 22 / 1 |

At 0 dB, the simulated fan raised primary calls from 0 to 30 of 30 single-site inputs and from 0 to 60 of 60 paired inputs. A drifting tone at that level triggered all primary predictions, 22 confirmed calls and one strict call in the paired group. The same artificial tone can affect two microphones. These are correlated probes with fixed backgrounds. They indicate susceptibility, without estimating real-world error rates.

## What would a stronger test require?

Freeze the model and a minimum acceptable recall before testing once on new patients from different sites. Include single-microphone setups and recorders that were rare in training. Have multiple experts label sounds without seeing the predictions. Report disagreements, the number of patients receiving calls and patient-level uncertainty alongside precision and recall.

For a sense of sample size, even with zero false calls it would take 59 independent patients **receiving calls** for the one-sided 95% upper limit on the proportion with any false call to fall below 5%. That example concerns a patient-level event. Repeated breaths from one person cannot substitute for additional patients, and no finite test can establish perfect precision in future use.

## Reproducibility

The reference run used the [training selection](../reports/confirmation_stress.json) and [machine-readable plan](../reports/confirmation_plan.json) below. We recorded both hashes locally before acquiring the SPRSound test files. The [receipt](../reports/sprsound_receipt.json) links the exact plan to the verified content. This is a local record without a public timestamp. Earlier ICBHI results were already known.

| Record | SHA-256 |
|---|---|
| Plan | `189d9143f75b57764b5728a053a07ec3aa0aad9f405781773210572f97632624` |
| Training selection | `73c073cb059d7b36b58ebc42b16242d98b3f77caee5e9675e38401b8b452bb00` |

The training cutoffs were −1.539695 for the primary cycle score and 0.60 for phase support. The time-shifted and frequency-shifted controls reached 0.351 and 0.376. The separate event cutoffs were −1.181697 and 4.546024. Values here are rounded for readability. The plan contains the full values, source file hashes and environment.

The earlier transfer selection, score fingerprint and counts reproduced exactly. The standalone logistic regression also reproduced the stored metrics. The [ICBHI audit](../reports/dataset_audit.json) found no shared patient, decoded waveform or resampled cycle across the split. The [cross-source screen](../reports/source_audit.json) found no exact half-second patch match in 21 comparisons between seven groups. Some recordings supplied no eligible patches and signal transformations can evade the screen. These checks cannot establish patient identity across different collections. HF_Lung_V1 offers date groups only.

A second run from a clean source copy used the same cached data, local environment and device. It repeated all inner and outer fits. The training report, plan, evaluation JSON and figure matched byte for byte. This checks computational reproducibility on one machine. It adds no patients to the evaluation.

[Reproduction commands](../README.md#reproduce-the-experiment) · [Source details and licenses](data.md)
