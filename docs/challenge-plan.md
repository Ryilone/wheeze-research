# How the follow-up selects wheeze detectors

[Overview](../README.md) · [Original evaluation plan](confirmation-plan.md) · [Selection code](../followup/selection.py) · [Nested checks](../followup/nested.py)

**Research and education only.** The outcome is an expert annotation of a wheeze in a supplied breathing cycle. The patient split, all 6,898 cycles and the definition of a positive are unchanged. This follow-up asks two separate questions.

1. Can a new decision rule detect more wheezes **and** classify more cycles correctly than the transfer model?
2. Can a precision rule detect at least one wheeze and make **zero false calls**?

Each rule must earn its own results. A joint success requires one rule to beat both transfer counts and have no false alarms. An empty set of calls has undefined precision. Every annotated wheeze stays in the recall denominator, including those without an aligned microphone. Every cycle counts for accuracy. We report wheeze precision separately from micro precision, which equals accuracy for these binary decisions.

## What was known

The [timed experiment](confirmation-results.md) had already been evaluated. Its primary rule gained 28 correct cycles but lost six true detections relative to transfer. Its strict rule made 28 false calls. These are reused ICBHI test patients. No further SPRSound test evaluation is part of this comparison.

Six independent AI agent sessions were given pseudonymized, patient-grouped **training** inputs and the same five sets of predictions on 4,025 cycles from 77 people. They could use single-cycle acoustics and only recordings within the same session to predict a cycle. Each had one nomination. A seventh session proposed diagnostic checks. The developers were instructed to avoid prior results, with no technical access barrier. The evaluator knew earlier test results. This was an exploratory exercise, with no independent registry or formal blinding.

The local decision procedure was recorded before the evaluator opened the developer summaries. The original text has SHA-256 `5ec0fff6b17e864c31f478aac49e690d501343e10554e74f4dbf39d4630f6a09`. The [nomination digests](../followup/selection.py) identify the original submissions before consolidation. This public account includes implementation clarifications after the first training screen, before the comparative channel checks, two new partitions or any follow-up test scoring. The full code and this document are fingerprinted again in the training record. Local hashes establish which bytes were used, but cannot establish when someone saw a result.

## Nominations and search history

The [acoustic measures](../followup/acoustics.py) and [calibration grids](../followup/rules.py) reproduce the submitted rules. All comparisons use inclusive cutoffs. The search counts below describe developer exploration, not independent replications. The replay starts from the nominations.

| Track | Approach | Settings submitted on training data | Search before nomination |
|---|---|---|---|
| Detection | Same-time agreement (`crossdomain`) | Keep a timed call. Also accept a transfer score within one unit below its cutoff if both timed networks support a wheeze together, at a pooled score ≥ −1. | 18 logistic settings, 34 signals at four weights, six additive grids of 93 settings and six agreement grids of 65. A 35-point neighborhood check followed. |
| Detection | Local correction (`peers`) | Move the timed score 10% toward the local event score, by at most 0.2. Call at −1.59. | 61 variants plus baseline recuts. The final three-by-three grid gave the recurrence term zero weight. |
| Detection | Patient weighting | Withdrawn. Weighting patients more equally cost too many detections or correct cycles. | Eight logistic fits, 21 corrections and two boosted trees. |
| Precision | Refit margin (`robust`) | Average the timed score with the weakest of the periodicity, contrast and compressed branches. Call at 5.43. | 16 families including two references, each viewed at three margins. The full margin was preset. |
| Precision | Gliding tone (`ridge`) | Require timed score ≥ 3.5 and a 320 ms tonal path that stands out from its background, with purity score ≥ 0.7. The pitch can stay level. | About 5,600 settings across several gates. Analyses were repeated after correcting a spectrum indexing error. |
| Precision | Repeated pitch (`coincidence`) | Accept a strict transfer call, or a high-precision transfer call with a pitch recurrence score ≥ 0.05. | A 60-setting grid, seven versions including controls and four tests of an alternative comparison using shifted pitch. |

The timed network uses ICBHI and two training supplements. Its external reference uses only the supplements. The two models share training data. Same-time agreement computes a soft minimum of their wheeze logits in each real cell, then a log-mean-exp across those cells. Repeated pitch tests whether another breath in the same session has the same pitch at the same breathing phase more often than when shifted by a quarter to three quarters of a cycle.

## First screen

Five assignments cover the **same people**. Each has its own model fits. In order, these are the balanced patient groups, recorder holdout, two shuffled patient groupings and a grouping by median tonality. Recorder holdout excludes all users of the evaluated recorder from fitting, even on their other recordings. No candidate can average five fits to score an ICBHI cycle. The earlier logistic and transfer experiments used the same repaired train/test split.

**Detection.** Require positive average gains in detections and correct cycles over transfer, no reduction in mean recall across the 38 patients with wheezes on average, and a positive average gain in true detections at matched call counts. For the last check give transfer its highest-ranked cycles, breaking any ties in its favor. Rank survivors by their worst gain across both counts and all assignments. Break ties by worst change in patient-average recall, then fewer calibrated choices and source digest.

**Precision.** Require zero false calls, true detections in at least two people in each assignment and evidence beyond moving one cutoff. We operationalized this last check after the developer reports. A rule must accept a score at or below a rejected score in at least one assignment for each of transfer and timed scores. One reversal suffices, which is weak evidence. The nested check also compares each finalist with transfer alone and the timed score alone, recalibrated by the same procedure. These controls cannot become finalists.

**Rank precision candidates** by the lowest worst false-positive rate, FP divided by annotated negatives, over the following development conditions. Then prefer more people detected in the weakest clean assignment, then more true detections in the weakest clean assignment, then fewer calibrated choices and source digest. This favors sparse calls. Include recall and coverage with every precision result.

- Apply the same grouped patient fits to each of the two [channel simulations](../followup/channel.py). Reconstruct complete training recordings in file order. The combined condition applies an equalizer, spectral subtraction and compression. The degraded condition applies a narrower bandpass, stronger subtraction, compression and packet loss. The first condition uses a rounded difference in training spectra, including one person's target spectrum. Both conditions keep every cycle and use the original annotations only to measure sensitivity to corruption.
- For HF_Lung_V1, average the five grouped fits' raw component outputs before correction. Use the 477 recordings from 23 reserved date groups for development. All 2,385 windows contribute to recording context. Exclude 12 ambiguous windows with 10–90 ms of labeled wheeze from counts. This leaves 694 positives and 1,679 negatives. Other dates trained the networks. Shifted dates cannot establish patient independence.

These are previously used development conditions. The channel tests cannot tell whether a wheeze would still be audible to an expert after processing. With full training cutoffs we separately check that changing row order or grouping keys and evaluating a whole session on its own preserve decisions.

## Additional diagnostics

The initial brief asked for gains in every assignment. The selection plan allows positive averages to advance a hypothesis to refitting. The stricter diagnostic requires all detection gains to hold separately in every assignment, including after removal of the person who helped each count most. Matched-call gain must be positive and patient-average recall must hold in each assignment. Only this diagnostic treats a loss of up to 10⁻¹² in mean recall as a rounding error. Selection uses exact comparisons on the computed values. For precision, require no false calls, more true calls than strict transfer, at least as many people detected as strict transfer and at least ten in all, with at most half of hits from one person.

For accuracy changes, average each person's contribution across the five assignments. Draw 10,000 patient bootstrap samples within the two strata defined by any wheeze. Use the 95th percentile of the largest standardized sampling error across submitted detection methods to give a one-sided lower limit per 1,000 cycles. Patient-average recall changes use percentile intervals. The adjustment covers two submitted detectors. It cannot account for the many unpublished variants used to design them. All intervals condition on fitted models.

## Two new training partitions

For each of seeds 20261221 and 20261222, start a NumPy default generator. Sort the original training patient IDs. Permute people with wheezes, then those without, concatenate and deal continuously into five groups. These are new assignments of the same 77 people. All choices made while inventing the methods still depend on this collection.

For each outer group, exclude those patients entirely and exclude the corresponding group of SPRSound training patients. Only ICBHI is reshuffled. The SPRSound groups stay the same across both partitions. Rebuild all five inner assignments, base fits, the external reference, the background correction and the earlier transfer and timed cutoffs. Recalibration covers settings within the two selected families. It cannot undo the earlier choice of the families and search grids using all 77 training patients.

- **Same-time agreement.** Try allowances 0, 0.25, 0.5 and 1 with support cutoffs from −4 to 3 by 0.5. Also try accepting any extra support and declining all extra calls. Maximize average accuracy gain plus 0.1 times the mean patient recall gain. First prefer settings increasing both counts and preserving patient recall on every assignment. If none qualify, prefer both counts improving. Otherwise use the unrestricted maximum. Use the first tied setting. Missing cutoffs revert to the recalibrated transfer decision, or no calls if it is unavailable.
- **Refit margin.** Take the highest negative score plus 10⁻⁹. Add the 95th percentile of the absolute score differences across assignment pairs on cycles with mean score at least two. Use a margin of nine for fewer than five such cycles. Round the cutoff to two decimal places as submitted.
- **Gliding tone.** Check thresholds from −1 to 9 by 0.25 against ridge cutoffs 0.50, 0.60, 0.65, 0.70, 0.75, 0.80 and 0.85. Maximize the smallest number of true calls across the five assignments subject to no false calls. Break ties in grid order, timed threshold first.

An unavailable precision cutoff gives no calls on that fold. Refit on all remaining patients before scoring each outer group once. Pool the resulting decisions within each partition. Compare ranks only within a common fitted fold. Results with cutoffs from all 77 people are sensitivity checks only. In addition to the 10,000-draw paired analysis for the detection rule, resample the 77 patients 2,000 times per partition for metric intervals. Suppress the precision interval when true calls or false calls are absent. Report the one-sided 95% exact upper limit on the proportion of patients with any false call among all patients and among those called. The limits assume independent patients with a common risk. They describe patient-level outcomes and give no guarantee for future calls.

On the first partition, [recompute the full scoring path](../followup/probes.py) with half and double gain, pink noise 20 dB below cycle RMS, 50 ms removed from each end and each cycle in isolation. Add tones at 150, 250 or 400 Hz, 20 or 10 dB below cycle RMS, to annotated negatives only. Only false-call counts are meaningful for the tone conditions. The probes cannot change eligibility.

## Retrospective evaluation

A detection candidate must have more true detections and more correct cycles than recalibrated transfer on **both partitions**. A precision candidate must make at least one true call with **zero false calls** on both. No runner-up or combination replaces a failed rule. Screened-out methods get no test evaluation.

If a candidate qualifies, record the full training file's SHA-256 before scoring. The [evaluation command](../followup/experiment.py) checks the training record, code fingerprints and model choices before loading ICBHI test cycles. Compare each surviving rule on all 2,873 cycles from the original 49 test patients and report the outcome regardless of success. Replays only verify the frozen comparison. No ruling supports diagnosis, and no finite cohort establishes perfect precision in future patients.
