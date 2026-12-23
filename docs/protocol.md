# Evaluation protocol

*ICBHI-only evaluation. The [transfer experiment](transfer.md) uses the same patient split and introduces separate decision rules.*

The unit of prediction is one expert-segmented respiratory cycle. Every cycle receives a binary prediction at each available cutoff. Sessions are used for acoustic context. All counts and percentages refer to cycles unless marked otherwise.

The split audit checks for shared patient IDs and shared pairs of WAV byte length and CRC-32 from the ZIP directory. The latter catches exact file copies. Re-encoded recordings or partially overlapping audio can escape this check.

## What would count as success?

The original logistic model made 2,092 correct predictions on 2,873 test cycles. It detected 276 of 606 annotated wheezes and made 451 false alarms. The **strict cutoff** decides the 99% target. It must meet **all three conditions together** on those same cycles. The primary cutoff answers the broader question of how well the model detects wheezes while protecting recall. The conservative cutoff is a sensitivity analysis. Neither replaces the strict result after evaluation.

| Goal | Exact condition |
|---|---|
| Improve accuracy | More than 2,092 correct predictions |
| Improve recall | More than 276 true positives |
| Reach 99% precision | At least one true positive and `100 × TP ≥ 99 × (TP + FP)` |

Precision is the proportion of positive predictions that agree with the wheeze annotation. For 277 true positives, two false alarms pass the precision check and three fail. All checks use counts before rounding. Accuracy measures the proportion correct across both classes. Average precision (AP) summarizes the precision–recall curve over cutoffs and has a different interpretation.

Here, **overall precision** pools wheeze calls across all cycles, patients and recorders. The report also provides `precision_averages` to distinguish common conventions. Micro precision over both classes equals accuracy in this single-label task. Macro precision gives the two classes equal weight, while weighted precision uses their true cycle counts. Both are undefined if either class has no predictions.

The target counts stay fixed even if a rerun differs from the original logistic model. Paired changes compare models fitted in the same run. The JSON includes the 5th, 50th, 95th and 99th score percentiles and SHA-256 fingerprints of the ordered scores encoded as little-endian 64-bit floats. An identical fingerprint confirms identical scores for that run. Different hardware may produce slightly different scores even when the final decisions agree.

## What was known before the revised evaluation?

The original logistic regression had already been evaluated on the same 49 test patients. Its high false alarm rate on one recorder motivated work on background normalization. The revised model, scoring rules and comparisons were chosen with the 77 training patients. The test set is a reused benchmark. It cannot establish generalization to a new clinic or dataset.

The training exploration included alternative signal representations, neural architectures, loss functions, augmentation and ways of using session context. Selecting among these using the same patients can make the training results optimistic. No evaluation subgroup receives a special cutoff. No cycle is removed because the model is uncertain, the recording is noisy or the annotation seems surprising.

## How the decision rules are set

1. Assign each training patient to one of five folds, approximately balancing the positive and negative cycle counts. Train on the other four folds and predict the excluded patients. Repeat until each training cycle has one out-of-fold score.
2. For the **primary** cutoff, require at least 50% recall and 75% accuracy in each fold. These development floors exceed the original test point estimates. Among qualifying cutoffs, maximize recall if pooled precision reaches 99%. Otherwise maximize pooled precision, breaking ties by recall. If no cutoff meets both floors, explicitly report a fallback to maximum F1.
3. Build three additional sets of training predictions. Two repeat five-fold validation with shuffled patient groups (seeds 42 and 617). The third holds out one recorder type at a time and excludes every patient who used that type, even their recordings made with other equipment. Each set scores the same 4,025 cycles once.
4. For the **strict** cutoff, require at least 99% precision separately on each complete prediction set, then maximize the lowest recall across the four sets. Prefer the higher cutoff in a tie. If no common cutoff qualifies, report it as unavailable. The strict rule has no recall floor. Its main purpose is to measure how many wheezes are missed when prioritizing precision.
5. As a **conservative** sensitivity analysis, repeat the strict selection requiring zero false positives and at least 100 positive calls in each training prediction set. The minimum avoids treating a tiny handful of correct calls as strong evidence for 99% precision. It supplies no confidence guarantee. This setting shows the recall cost of adding a margin against false alarms.
6. Refit the acoustic models on all training patients. Apply the preselected numerical cutoffs using the inclusive rule `score ≥ cutoff`. These scores are uncalibrated. A different number of training examples or different hardware can shift them.

The four sets reuse patients and labels. Meeting a target on them is a calibration result. The optional nested run repeats steps 1–5 inside each outer training partition and applies those cutoffs to the already excluded outer patients. If a strict or conservative cutoff is unavailable in an inner run, every outer cycle for that setting counts as a negative prediction, including any misses. The nested run isolates cutoff selection while retaining the influence of earlier model design choices.

## Comparisons and uncertainty

- **Constant reference.** Use the training prevalence as every score and classify every cycle as negative. Its recall is zero and positive precision is undefined.
- **Original model.** Repeat the grouped search over two acoustic feature sets and four regularization strengths. Maximize out-of-fold AP, then choose the cutoff maximizing out-of-fold F1. This recreates the original classifier in the same run.
- **Cycle-only comparison.** Disable all session pooling on the revised acoustic scores. Choose a separate primary cutoff using the original five training folds. This estimates how much the extra audio context contributes. In the results file, paired changes for this comparison are the cycle-only metric minus the primary metric with context.
- **Ranking limits.** After freezing predictions, summarize the test precision–recall curve. Compute whether any single score cutoff could satisfy all three conditions, the highest empirical precision compatible with both improvements and how many true positives could be obtained at 99% precision. These are retrospective bounds on this ranking. The code never returns a cutoff from this calculation or uses it to change predictions.
- **Patient bootstrap.** Draw 49 test patients with replacement 2,000 times using seed 42. Keep every cycle of each draw, including repeated patients. Compare the revised and original models on identical draws. Report the 2.5th and 97.5th percentiles for each metric and paired change. Exclude draws missing a class, and skip undefined precision only for statistics requiring it.

The intervals describe variation in patient mix with the fitted models and cutoffs fixed. They omit model search, retraining, threshold selection and distribution shifts. A handful of patients can dominate pooled precision. With very few false positives, even a narrow bootstrap interval can overstate the evidence for rare errors.
