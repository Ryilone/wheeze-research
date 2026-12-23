# Can a detector find more wheezes without adding errors?

[Overview](../README.md) · [Selection plan](challenge-plan.md) · [Training results](../reports/challenge_training.json) · [Reproduce this comparison](#reproduce-this-comparison)

**Only the precision rule qualified. On the test patients just 7 of its 48 calls matched a wheeze.** Refit margin made 41 false calls and missed 599 of 606 wheezes, giving **14.58% precision, 1.16% recall and 77.72% accuracy**. Neither the 99% nor the 100% precision target was reached. The rule had made no false calls in two development checks on the same 77 training patients. The second candidate, designed to improve accuracy and recall, failed one of those checks and received no test score.

We tested two ideas on training patients. **Same-time agreement** keeps the timed detector's calls and can add a near miss when two networks find evidence of a wheeze in the same part of a breath. **Refit margin** averages the timed score with the lowest of three acoustic scores. It requires a high value even after allowing for how much those scores changed across fits. A positive prediction is a call. TP and FP count correct and false calls, FN counts missed wheezes and TN counts correct negatives.

This is an exploratory study of expert sound annotations. It cannot diagnose illness. The original test patients never entered a training fold. Earlier results on those patients were already known, including poor performance on one recorder. Any further test results describe this reused benchmark. No SPRSound test data entered this follow-up.

## Which calls changed on the 49 test patients?

Each row covers 2,873 cycles, including 606 wheezes from 26 patients. The [test file](../reports/challenge.json) confirms zero patient overlap and reproduces the earlier transfer counts and timed prediction fingerprint. These numbers come from a refit on all 77 training patients. The 49 test patients never set the cutoffs.

| Rule | TP | FP | FN | TN | Precision | Recall | Accuracy | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Transfer | 430 | 444 | 176 | 1823 | 49.20% | 70.96% | 78.42% | 0.581 |
| Timed primary | 424 | 410 | 182 | 1857 | 50.84% | 69.97% | 79.39% | 0.589 |
| Refit margin | 7 | 41 | 599 | 2226 | 14.58% | 1.16% | 77.72% | 0.021 |

The next table compares each qualifying rule with **transfer** on the same cycles. A person can receive both a true and a false call. Mean recall averages recall over all 26 people with a wheeze, counting a complete miss as zero.

| Rule | Added TP | Lost TP | Added FP | Removed FP | People called | With TP | With FP | Mean recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Refit margin | 0 | 423 | 0 | 403 | 10 | 5 | 7 | 4.5% |

Every refit margin call was also a transfer call on these patients. The stricter rule removed 403 false calls but lost 423 detections. It classified **20 fewer cycles correctly** than transfer and 34 fewer than always predicting no wheeze. With 98.19% specificity and 1.16% recall, its balanced accuracy was 49.67%. The 41 false calls came from seven people. Two of those seven also had correct calls. Among the 26 people with wheezes, the rule missed 21 entirely. One person accounted for three of the seven detections.

The held-out report contains no breakdown by recorder for this rule. The earlier recorder findings below describe the previous models. They cannot identify the source of these 41 errors.

<details>
<summary>How uncertain are the changes on the test patients?</summary>

Each of 2,000 draws resampled the 49 patients with all their cycles together. The two right columns give the change from transfer in percentage points and its paired interval. Intervals hold the fitted models and thresholds fixed. Reuse of this benchmark, variation in fitting and a change of recording setting introduce uncertainty outside these intervals.

| Rule | Metric | Estimate | 95% interval | Δ points | Paired 95% interval |
| --- | --- | ---: | ---: | ---: | ---: |
| Refit margin | Precision | 14.58% | 2.9% to 42.9% | −34.62 | −50.22 to −10.64 |
| Refit margin | Recall | 1.16% | 0.2% to 2.6% | −69.80 | −80.06 to −58.44 |
| Refit margin | Accuracy | 77.72% | 69.5% to 85.0% | −0.70 | −8.72 to +8.17 |

The paired intervals for the changes in precision and recall lie below zero. The accuracy interval spans losses and gains. All 2,000 draws had calls from both models.

Seven of ten people with calls had a false alarm. The one-sided 95% upper limit for that patient proportion is **91.3%**. For all test patients the count is seven of 49 and the upper limit is **25.2%**. These exact binomial limits assume independent patients with common risk. They do not measure the probability that a particular prediction is correct. The intervals are descriptive given earlier results on these patients.

</details>

## What would count as success?

The [transfer model](transfer-results.md) found 430 of 606 wheezes, made 444 false calls and got 2,253 of 2,873 cycles right. Beating its recall takes 431 or more detections. With zero false calls, 431 detections would also give 2,698 correct classifications and 93.91% accuracy. At 431 detections the earlier 99% precision target allows at most four false calls, or 0.18% of the 2,267 negatives. All three objectives must hold for **the same rule**.

**How much would correcting one recorder help?** The timed primary rule needs seven more detections and 410 fewer false calls for the full target. Even with all 606 wheezes found, 99% precision would permit only six false calls. Imagine correcting every one of its [Littmann 3200 errors](confirmation-results.md#where-did-errors-occur) while leaving all other predictions alone. It would gain nine detections and remove 272 false calls. That leaves 433 true calls and 138 false ones, or 75.83% precision. This is a hypothetical upper bound for a change confined to that recorder. The [offline check](../examples/overview.py) derives it from the saved counts.

**Moving the refit margin cutoff cannot reach the joint target.** Raising it above 5.43 can retain at most the seven existing detections. Lowering it to find more wheezes keeps all 41 false calls. Even if it then caught all 606 wheezes without another false call, precision would be at most 606 / 647, about **93.66%**. This bound follows from the counts above. It applies to a cutoff on this fixed score on these cycles. We did not try alternative cutoffs on the test set.

Same-time agreement can add detections but cannot retract a timed primary call. On this split the [timed primary rule](confirmation-results.md) already has 410 false calls. Even finding all 606 positives without another false call would leave precision at or below 59.65%. To reach the joint target a rule would have to reject some existing calls while finding new wheezes.

**The training patients also exposed a limit.** Across five calibration assignments, a rule that can only become more willing to call a wheeze as any of the [five timed decision scores](confirmation-plan.md#can-threshold-changes-or-reweighting-meet-the-joint-goal) increases could detect at most 303 to 359 of 786 wheezes with zero false calls. Beating transfer recall would require at least 104 to 106 false calls, depending on the assignment. These bounds apply to those five inputs. Refit margin also uses three component scores separately, so the simpler 93.66% bound above is the one that applies to its cutoff.

## Why zero false calls in training can be misleading

A rule can make very few confident calls and still miss most wheezes. The stricter decisions in the earlier studies show another risk. Three of the four rules below made only correct calls in nested checks on the 77 development patients. All four made substantially more false calls on the 49 test patients.

| Earlier rule | Nested correct calls | Precision | Recall | Test correct calls | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ICBHI ensemble, strict | 295 of 296 | 99.66% | 37.53% | 133 of 399 | 33.33% | 21.95% |
| Transfer, strict | 85 of 85 | 100.00% | 10.81% | 44 of 136 | 32.35% | 7.26% |
| Timed, confirmed | 120 of 120 | 100.00% | 15.27% | 11 of 41 | 26.83% | 1.82% |
| Timed, strict | 44 of 44 | 100.00% | 5.60% | 10 of 38 | 26.32% | 1.65% |

The two cohorts contain 786 and 606 wheezes respectively. Each entry gives correct calls out of all positive predictions. Every test model used a fresh fit on all training patients. Those fits can change the score scale. Many design decisions also drew on the development patients. See the [original ensemble](validation.md), [transfer](transfer-results.md) and [timed comparison](confirmation-results.md) for details.

The [recording audit](../reports/dataset_audit.json) shows one important change in the data. The Littmann 3200 supplied only eight negative training cycles. It supplied 357 negative test cycles, including all 28 false alarms under the timed strict rule. The training set contained no second patient to check how this recorder generalizes to another user of the same device. The counts mix recorder, patient and collection effects. They cannot establish what caused a particular mistake.

| Recorder | Training patients | Wheezes | Negatives | Test patients | Wheezes | Negatives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AKGC417L | 16 | 479 | 1,962 | 16 | 402 | 1,503 |
| Litt3200 | 1 | 20 | 8 | 10 | 117 | 357 |
| LittC2SE | 23 | 170 | 424 | 0 | 0 | 0 |
| Meditron | 40 | 117 | 845 | 24 | 87 | 407 |

Each recording contributes to one row. Patients using more than one recorder appear in multiple rows. Recorder names never enter the classifier as predictive inputs. All recorders remain in the evaluation.

## Which rules qualified for evaluation?

Both development checks cover the **same 77 training patients** and all 4,025 cycles, including 786 wheezes from 38 people. The partitions change how patients are grouped. In each of five outer folds, we rebuilt the models, background correction and cutoffs without the patients being scored. The developers had already used these patients to invent the rules and choose their search grids.

Same-time agreement needed more true calls **and** more correct classifications than the refitted transfer model on both partitions. Refit margin needed at least one true call with **zero** false calls on both partitions. A rule that made no calls would miss every wheeze and have undefined precision. No other candidate could take the place of a failed rule.

| Training partition | Extra wheezes | Extra correct cycles | Detection passes | Precision TP / FP | Precision passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20261221 | +13 | +1 | Yes | 74 / 0 | Yes |
| 20261222 | +15 | 0 | No | 53 / 0 | Yes |

### What changed when we refitted the cutoffs?

The two sets below use seeds 20261221 and 20261222, in that order. Accuracy counts all 4,025 cycles, recall counts all 786 wheezes and precision counts only positive predictions. “People TP / FP” counts patients with at least one true or false call. These groups can overlap. Mean recall gives each of the 38 people with wheezes equal weight.

| Set | Rule | TP / FP | Precision | Recall | Accuracy | People TP / FP | Mean recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Transfer | 667 / 154 | 81.24% | 84.86% | 93.22% | 31 / 26 | 64.6% |
| 1 | Timed primary | 678 / 161 | 80.81% | 86.26% | 93.32% | 31 / 28 | 66.9% |
| 1 | Same-time agreement | 680 / 166 | 80.38% | 86.51% | 93.24% | 33 / 29 | 69.7% |
| 1 | Strict transfer | 130 / 0 | 100.00% | 16.54% | 83.70% | 9 / 0 | 8.8% |
| 1 | Timed strict | 40 / 0 | 100.00% | 5.09% | 81.47% | 5 / 0 | 2.0% |
| 1 | Refit margin | 74 / 0 | 100.00% | 9.41% | 82.31% | 10 / 0 | 4.5% |
| 1 | Timed score alone | 94 / 0 | 100.00% | 11.96% | 82.81% | 10 / 0 | 5.2% |
| 1 | Transfer score alone | 9 / 0 | 100.00% | 1.15% | 80.70% | 3 / 0 | 0.7% |
| 2 | Transfer | 658 / 178 | 78.71% | 83.72% | 92.40% | 32 / 29 | 66.1% |
| 2 | Timed primary | 672 / 182 | 78.69% | 85.50% | 92.65% | 33 / 29 | 70.0% |
| 2 | Same-time agreement | 673 / 193 | 77.71% | 85.62% | 92.40% | 33 / 32 | 70.1% |
| 2 | Strict transfer | 121 / 1 | 99.18% | 15.39% | 83.45% | 8 / 1 | 6.4% |
| 2 | Timed strict | 62 / 1 | 98.41% | 7.89% | 81.99% | 6 / 1 | 2.6% |
| 2 | Refit margin | 53 / 0 | 100.00% | 6.74% | 81.79% | 8 / 0 | 3.0% |
| 2 | Timed score alone | 120 / 0 | 100.00% | 15.27% | 83.45% | 11 / 0 | 6.8% |
| 2 | Transfer score alone | 0 / 0 | Undefined | 0.00% | 80.47% | 0 / 0 | 0.0% |

Same-time agreement added 13 detections and 12 false calls in the first partition. In the second it added **15 detections and 15 false calls**, leaving the number of correct classifications unchanged. Removing the single patient who helped accuracy most would leave five fewer correct classifications than transfer in either partition. The rule failed the second partition and received no test score.

Refit margin made no false calls here, but missed 712 and 733 of the 786 wheezes. In one outer fold of the second partition, it missed all 24. Strict transfer found 130 wheezes without a false call in the first partition and 121 with one false call in the second. Refit margin would fail the stricter requirement to find more wheezes than strict transfer.

Using the same margin procedure on the timed score alone found **94 and 120** wheezes with no false calls. That control outperformed the finalist on both development partitions. The transfer score alone found nine and zero with no false calls. The plan reserved both controls for comparison only. Applying the full-training settings back to the nested scores would give 93 and 63 true calls for refit margin. Those cutoffs used the evaluated people and played no role in eligibility.

<details>
<summary>Individual folds, settings and patient uncertainty</summary>

The first digit identifies the partition, the second its outer fold. Differences compare same-time agreement with transfer. The agreement settings are the allowed distance below the transfer cutoff and the minimum evidence from both networks. “Always” permits any evidence level and “never” keeps the timed rule alone. The strict setting is the cutoff on the average of the timed and weakest acoustic scores. A fold with no available strict setting makes no positive calls and all its wheezes count as misses.

| Set.fold | People | Cycles | Wheezes | Δ TP | Δ correct | Agreement settings | Strict TP / FP | Strict settings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.1 | 16 | 866 | 52 | +7 | +3 | 1, -1.0 | 2 / 0 | 4.97 |
| 1.2 | 16 | 1345 | 311 | +3 | −9 | 0.5, -0.5 | 20 / 0 | 6.03 |
| 1.3 | 15 | 676 | 138 | −2 | +2 | 0.5, -1.5 | 18 / 0 | 5.56 |
| 1.4 | 15 | 527 | 99 | +4 | +5 | 0.5, -1.5 | 19 / 0 | 5.3 |
| 1.5 | 15 | 611 | 186 | +1 | 0 | 0.5, -1.0 | 15 / 0 | 6.08 |
| 2.1 | 16 | 1448 | 247 | +3 | −10 | 0.25, -2.0 | 13 / 0 | 5.73 |
| 2.2 | 16 | 807 | 210 | +5 | +2 | 1, -1.5 | 30 / 0 | 5.23 |
| 2.3 | 15 | 609 | 91 | +2 | 0 | 1, -1.0 | 5 / 0 | 5.53 |
| 2.4 | 15 | 526 | 214 | +4 | +10 | 0.5, -1.5 | 5 / 0 | 6.01 |
| 2.5 | 15 | 635 | 24 | +1 | −2 | 0.25, -1.5 | 0 / 0 | 6.96 |

These 95% intervals come from 2,000 resamples of whole patients, with predictions fixed. We suppress the precision interval when there are no true calls or no false calls. The final two columns give one-sided 95% upper bounds for the proportion of people with **any** false call, among called patients and among all 77. They assume independent patients with common risk. Model selection, correlated folds and changes of hospital or device add uncertainty that these intervals omit.

| Set | Rule | Precision | Recall | Accuracy | People with FP among called | Upper, called | Upper, all |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Same-time agreement | 72.8% to 86.0% | 77.6% to 92.7% | 91.4% to 95.2% | 29 of 39 | 85.4% | 47.6% |
| 1 | Refit margin | Suppressed | 4.9% to 15.0% | 76.0% to 88.5% | 0 of 10 | 25.9% | 3.8% |
| 2 | Same-time agreement | 70.7% to 83.3% | 77.8% to 91.7% | 90.6% to 94.6% | 32 of 39 | 91.3% | 51.6% |
| 2 | Refit margin | Suppressed | 2.6% to 11.4% | 75.4% to 88.0% | 0 of 8 | 31.2% | 3.8% |

The next check gives transfer the same number of calls as same-time agreement in each fold, favoring transfer in a tie. The removal columns omit the person helping each gain most, separately for each count, with no refit. The lower limit and the mean recall interval use 10,000 patient draws within groups with and without a wheeze. These checks cannot change eligibility.

| Set | Matched Δ TP | Δ TP after removal | Δ correct after removal | Δ correct per 1,000 | Lower limit | Mean recall Δ (points) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | +4 | +7 | −5 | +0.25 | -4.46 | +5.15 (−0.16 to +12.62) |
| 2 | +6 | +10 | −5 | +0.00 | -4.81 | +3.96 (−0.41 to +10.29) |

</details>

## How the two finalists were chosen

[Five nominations and one withdrawal](challenge-plan.md#nominations-and-search-history) began with the same training patients. Each entry gives **TP / FP** under a different assignment. The last column gives the range of patients detected across assignments. The predictions came from models fitted without the scored patient, then the calibration and nomination steps used all 77 people. Adding the columns would count each cycle five times.

| Rule | Grouped | Recorder | Shuffle 42 | Shuffle 617 | Tone | Patients hit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Transfer | 653 / 136 | 644 / 126 | 654 / 131 | 655 / 142 | 655 / 148 | 29–32 |
| Timed primary | 656 / 124 | 647 / 124 | 657 / 129 | 661 / 128 | 664 / 136 | 29–30 |
| Same-time agreement | 661 / 132 | 651 / 130 | 660 / 135 | 666 / 136 | 668 / 143 | 30–31 |
| Local correction | 660 / 134 | 640 / 127 | 660 / 140 | 663 / 139 | 668 / 150 | 30–34 |
| Strict transfer | 165 / 0 | 141 / 0 | 175 / 0 | 183 / 0 | 164 / 0 | 10–12 |
| Gliding tone | 250 / 0 | 217 / 0 | 230 / 0 | 234 / 0 | 222 / 0 | 13–15 |
| Refit margin | 77 / 0 | 82 / 0 | 93 / 0 | 87 / 0 | 84 / 0 | 9–12 |
| Repeated pitch | 262 / 0 | 240 / 0 | 266 / 0 | 265 / 1 | 249 / 0 | 13–15 |

As a check on which recordings can affect a prediction, we also scored each of the 155 training sessions separately in every assignment. We changed the input order and renamed the grouping keys. The full-training decisions were unchanged. A model can still rely on later breaths or a second microphone in the same session.

**Detection.** Same-time agreement gained 6 to 13 detections and 2 to 18 correct cycles over transfer. It won on the weakest gain. The local correction lost ground on two assignments, and patient weighting was withdrawn. The gain in correct cycles for same-time agreement disappeared on two assignments after removing the person who helped most. The estimated gain averaged 2.58 correct cycles per 1,000. Its adjusted one-sided 95% lower limit was −0.03 per 1,000. That adjustment covers the two nominations and leaves out the many designs considered before submission.

**Precision.** Repeated pitch made a false call and dropped out. Both remaining candidates changed the order of at least one pair of decisions relative to each single score. This is a modest requirement. At the nominated timed cutoff, gliding tone rejected only one negative that would otherwise have qualified across the five assignments. The refit margin failed the stricter coverage check. Gliding tone passed it.

### Simulated channels and reserved recordings

The plan ranked the two precision candidates by their highest false-positive rate across three conditions. This rate divides false calls by annotated negatives. Precision divides true calls by all calls. A rule that rarely calls can have a very low false-positive rate and still have poor precision.

| Candidate | Condition | TP | FP | FN | TN | Precision | Recall | FP rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gliding tone | Combined | 147 | 0 | 639 | 3239 | 100.00% | 18.70% | 0.000% |
| Gliding tone | Degraded | 113 | 0 | 673 | 3239 | 100.00% | 14.38% | 0.000% |
| Gliding tone | HF_Lung | 201 | 17 | 493 | 1662 | 92.20% | 28.96% | 1.013% |
| Refit margin | Combined | 32 | 0 | 754 | 3239 | 100.00% | 4.07% | 0.000% |
| Refit margin | Degraded | 33 | 0 | 753 | 3239 | 100.00% | 4.20% | 0.000% |
| Refit margin | HF_Lung | 82 | 5 | 612 | 1674 | 94.25% | 11.82% | 0.298% |

**Refit margin won the precision comparison.** After the first screen, both remaining candidates made no false calls in the two channel simulations. On HF_Lung, refit margin made five false calls in 1,679 negative windows (0.30%). Gliding tone made 17 (1.01%). The plan favored the lower worst false-positive rate. That choice cost detections. Refit margin found 82 of 694 wheezes on HF_Lung, compared with 201 for gliding tone. The full training cutoffs were 5.43 for refit margin, 5.03 for its timed-only control and 10.66 for its transfer-only control.

Both [channel simulations](../followup/channel.py) reuse all 4,025 training cycles. We kept their original annotations even though processing can alter audibility. The separate HF_Lung check includes 2,373 labeled windows from 477 recordings on reserved dates. Twelve ambiguous windows supplied context only. The networks trained on other dates from this collection. Dates do not establish patient identity.

<details>
<summary>How do changes to the signal affect the decisions?</summary>

The first partition also tested sensitivity to gain, noise 20 dB below the signal, trimming 50 ms from each end, and scoring a cycle without other breaths or microphones. Every feature and score was recalculated with the same fitted models and cutoffs. Counts are TP / FP relative to the original annotations. No expert relabeled the modified recordings.

| Condition | Transfer | Timed primary | Same-time agreement | Refit margin |
| --- | ---: | ---: | ---: | ---: |
| Original | 667 / 154 | 678 / 161 | 680 / 166 | 74 / 0 |
| Half gain | 667 / 154 | 678 / 161 | 680 / 166 | 74 / 0 |
| Double gain | 667 / 154 | 678 / 161 | 680 / 166 | 74 / 0 |
| Pink noise | 468 / 63 | 486 / 74 | 490 / 75 | 28 / 0 |
| Trim boundaries | 657 / 148 | 678 / 153 | 680 / 160 | 70 / 0 |
| One cycle at a time | 453 / 34 | 504 / 56 | 512 / 61 | 52 / 0 |

For the tone probe we changed **only** the 3,239 annotated negatives. The cells show false calls and, in parentheses, additions and removals compared with the original. The tone level is relative to each cycle's root mean square amplitude. A tone can affect other cycles through session context. This probe can only tell us about the detector's sensitivity to interference.

| Added tone | Transfer | Timed primary | Same-time agreement | Refit margin |
| --- | ---: | ---: | ---: | ---: |
| No added tone | 154 | 161 | 166 | 0 |
| 150 Hz at −20 dB | 1692 (+1544, −6) | 659 (+528, −30) | 710 (+566, −22) | 0 (+0, −0) |
| 250 Hz at −20 dB | 754 (+644, −44) | 678 (+562, −45) | 734 (+604, −36) | 0 (+0, −0) |
| 400 Hz at −20 dB | 426 (+310, −38) | 305 (+215, −71) | 344 (+232, −54) | 0 (+0, −0) |
| 150 Hz at −10 dB | 2349 (+2205, −10) | 685 (+568, −44) | 784 (+651, −33) | 0 (+0, −0) |
| 250 Hz at −10 dB | 952 (+844, −46) | 425 (+337, −73) | 526 (+420, −60) | 0 (+0, −0) |
| 400 Hz at −10 dB | 585 (+465, −34) | 233 (+173, −101) | 301 (+214, −79) | 0 (+0, −0) |

On the first partition a 150 Hz tone at −10 dB raised false calls from 166 to 784 for same-time agreement and from 154 to 2,349 for transfer. Refit margin made no false calls in these six tone tests. It was sensitive to other changes. Adding pink noise reduced detections from 74 to 28, and scoring one cycle at a time reduced them to 52. These controlled changes cannot estimate error rates on another set of patients.

</details>

## What evidence would change the conclusion?

The two development partitions reused the same patients. A further reshuffle cannot supply another training patient recorded with the Littmann 3200. A more informative experiment would include multiple people with and without wheezes on each recorder, compare independent expert annotations, then evaluate one frozen rule on new patients at a different site.

Even a run with no false calls has limited statistical power. Only 26 test patients had wheezes. A perfect-precision rule could therefore call at most 26 people here. Under the [independence assumptions](confirmation-results.md#how-many-people-contributed), even zero false alarms in 26 called people gives a one-sided 95% upper limit of 10.9% on the fraction of called people with any false alarm. Getting that limit below 1% would take at least 299 independent people with calls and no false alarms. This calculation concerns people, and cannot certify 99% or 100% precision per cycle.

## Reproduce this comparison

For an offline check of the saved counts, selection logic, patient risk bounds and eligibility, run the following from the project root with Python 3.13. Only the standard library is needed.

```bash
python3 -m examples.verify_challenge
```

The reference run used CPython 3.13.13, Apple Silicon, MPS and four CPU threads. The first training run took about 5 h 12 min on this machine. Evaluation including refitting took about 32 min. Use the [separate instructions for other environments](#other-environments) if you expect a different base fit, including on CPU or CUDA.

### Exact replay

Follow the [full experiment setup](../README.md#train-from-scratch) through `python -m wheeze.fetch_spr` and stop there. Keep the environment active. The comparison uses all three training collections and the included timed reports. It needs no SPRSound test download. Run in one shell and stop at the first failure.

```bash
device=mps
mkdir -p runs
challenge=$(mktemp -d runs/followup.XXXXXX)
python -m followup --device "$device" --output-dir "$challenge"
python -m examples.verify_challenge --training-only --report-dir "$challenge"
cmp reports/challenge_training.json "$challenge/challenge_training.json"
```

This trains the published nominations from the source recordings and repeats both sets of nested fits. For just the initial screen and channel checks, add `--screen-only` to the training command and **stop immediately after that command**. This mode writes only `challenge_screen.json`. The remaining commands require a full training report. The program refuses to overwrite existing reports.

Only a rule that passes **both** partitions can reach this step. Keep the training file unchanged. The next command verifies its digest and retrains the base models. It checks the fitted cutoffs before reading the test cycles. For this reference run use the following commands in the same shell.

```bash
python -m followup --device "$device" --output-dir "$challenge" \
  --evaluate "$challenge/challenge_training.json" \
  --expect-training c54aea2a4199a2fd2aa20f7b9aa76f23886be07112a0841633eaf2a72784a3e3
python -m examples.verify_challenge --report-dir "$challenge"
cmp reports/challenge.json "$challenge/challenge.json"
```

For a replay, stop if the training comparison fails. The reference training file has SHA-256 `c54aea2a4199a2fd2aa20f7b9aa76f23886be07112a0841633eaf2a72784a3e3`. A repeat from a clean copy of the sources used the same local inputs, environment and hardware. Both training and evaluation reports matched byte for byte. This checks computation on one machine and adds no new patients. The digest identifies the file and has no independent timestamp.

### Other environments

A different fit is a separate experiment. First complete the [timed experiment](../README.md#train-from-scratch) on the chosen device, including its evaluation. Skip the exact-replay comparisons. Keep the same shell, device and environment. The commands below use its `$selection_hash` and the two reports in `$out` (`confirmation_stress.json` and `confirmation.json`). The code stops if the initial screen or the nominated calibration settings do not reproduce. Record such failures instead of substituting a different rule.

```bash
challenge=$(mktemp -d runs/followup.XXXXXX)
python -m followup --device "$device" --output-dir "$challenge" \
  --expect-base "$selection_hash"
python -m examples.verify_challenge --training-only \
  --report-dir "$challenge" --reference-dir "$out"
```

If neither rule qualifies, stop here. Otherwise save the training digest before evaluation, check that it matches the value printed by training, and retain the original file. Use your own digest and matching timed reports throughout. Omit the `cmp` commands.

```bash
python -c 'import hashlib, sys; print(hashlib.sha256(sys.stdin.buffer.read()).hexdigest())' \
  < "$challenge/challenge_training.json" > "$challenge/training.sha256"
cat "$challenge/training.sha256"
```

```bash
python -m followup --device "$device" --output-dir "$challenge" \
  --evaluate "$challenge/challenge_training.json" \
  --expect-training "$(cat "$challenge/training.sha256")"
python -m examples.verify_challenge --report-dir "$challenge" --reference-dir "$out"
```

The [code](../followup/experiment.py) rebuilds decisions and the [offline verifier](../examples/verify_challenge.py) checks aggregate consistency. Verifying individual predictions, patient assignments, signal transformations and uncertainty calculations requires the source data and a full rerun.
