# Does the two-call SPRSound result hold up?

**Study plan · 22 December 2026 · Research and education only**

The [2022 inter-subject evaluation](confirmation-results.md#a-separate-test-on-sprsound) of the timed model made two strict calls in two children. Both matched expert wheeze labels, but the rule missed 304 of 306 wheezes. The ordinary rule found 223 and made 37 false calls. We will test the same model and cutoffs on three later SPRSound releases. We will also evaluate one new combination of acoustic features and networks.

This is classification of **expert-delimited sound events**. It answers a different question from classifying a complete ICBHI breathing cycle or a SMART-Ped phone recording. We will keep each study separate. None supports diagnosis or treatment.

## What was known

Before designing this comparison we knew the earlier results, the later releases' documentation, and their file names, sizes and Git blob identifiers. We used these to check eligibility and patient overlap. We set the question, cohorts and endpoints before developing the new model. We will fix the methods below, run nested validation and save the fitted parameter fingerprints and cutoffs before downloading any later recording or annotation. This is a local record without an independent timestamp.

All new development used **2022 training children**. The earlier network also uses the same fixed ICBHI and HF_Lung_V1 training supplements as before. We used the earlier 2022 inter-subject result to identify the replication question and verify the original network. We never score the new model on that split. The 49 ICBHI test patients play no role in this comparison.

## Patients and events

Use the [SPRSound repository at the fixed revision](https://github.com/SJTU-YONGFU-RESEARCH-GRP/SPRSound/tree/bca1e51422a42a042441010081519610ef3845d0). Select all paired WAV and JSON files in each annual BioCAS test folder with a nonempty numeric patient prefix. Files without one cannot establish patient separation. Apply no sound quality, demographic, recording location or class filter.

| Release | Pairs | Missing ID | Eligible recordings | Distinct supplied IDs |
|---|---:|---:|---:|---:|
| 2023 | 871 | 47 | 824 | 92 |
| 2024 | 1,704 | 106 | 1,598 | 323 |
| 2025 | 1,309 | 237 | 1,072 | 161 |
| Total | 3,884 | 390 | 3,494 | 576 |

The [catalog](../replication/catalog.py) checks file lists, pair integrity and numeric ID separation across years and against all 2022 train and test files, including the intra-subject partition. Reject repeated WAV blobs within the eligible files or against 2022. Check decoded recordings across all selected files and the 2022 training and inter-subject cohorts. Identifiers cannot establish independence across different collections or reveal a child assigned a new number. HF_Lung_V1 lacks reliable patient IDs. Exclusion of missing IDs may bias the comparison.

Use every annotated interval in an eligible file. Files without events count toward recording coverage. They supply no observations, and children without events do not enter the event analysis. Preserve overlaps, report their number, order by start then end then input order, and allow up to one millisecond of rounding at the right edge. Stop for an unknown label, invalid interval, unexpected format or integrity error. Document any necessary compatibility fix before examining scores or class counts.

Wheeze and Wheeze+Crackle are positive. Normal, Coarse Crackle, Fine Crackle, Stridor and Rhonchi are negative. Ignore record-level annotations and gaps. Use whole-recording resampling from 8 to 4 kHz before taking half-open slices. The predictors use sound and the grouping of events within a single file. No patient ID, age, sex, diagnosis, position or release year enters the models. The boundaries themselves may reflect how experts annotated different sounds.

## Models

**Reference.** Rebuild the [timed event network](confirmation.md) with seed 230. It uses 4,025 cycles from the same 77 ICBHI training patients, 16,582 eligible HF_Lung_V1 fitting windows and 6,656 SPRSound training events. Its score combines local wheeze evidence and a penalty for other musical sounds. Use the original [plan](../reports/confirmation_plan.json) cutoffs of −1.18169656016044 and 4.546023897457831. Require the full unrounded score and decision digest on the 2022 inter-subject split to reproduce the [earlier result](../reports/confirmation.json).

**Challenger.** Add acoustic evidence from each event. The [feature extractor](../replication/acoustics.py) uses 80 ms Hann windows, a 10 ms hop and 64 bins from 50 to 837.5 Hz. It resamples the feature tracks at 96 relative times. Level, local contrast, phase coherence, peak strength and rise above background form five image channels. The first four also give 48 spectral measurements. Their mean, standard deviation, mean absolute change and three quantiles give 288 descriptors.

Fit a standard scaler and two radial basis support vector machines on each fitting set. The general machine uses all fitting events, C = 4 and twice the weight on positives. The specialist uses the same scaler but compares wheezes only with rhonchi and stridor, C = 3 and four times the weight on those negatives. Both use scikit-learn's scale convention for gamma.

A [second network](../replication/network.py) distinguishes four categories, grouping both kinds of crackle together, rhonchi with stridor, and mixed events with wheezes. Each of 18 epochs sees every fitting event, with 12 extra wheezes and four other musical sounds per batch. Use time reversal, frequency shifts, noise, gain and masking during training. Average logits over both time directions, the last five epochs and seeds 2026, 2027 and 2028. Let L be the wheeze logit minus log-sum-exp of the other three. Let G and S be the two SVM margins oriented toward wheeze.

```text
softplus(x) = log(1 + exp(x))
challenger = reference + 2G − softplus(1 − 2S) − softplus(1 − L)
```

The two penalties let disagreement reduce a call. Extremely confident network output alone cannot drive the score arbitrarily high. These are ranking scores, not probabilities.

**Development history.** We compared within-file context, spectral windows, linear models, tree ensembles, SVM settings, alternative negative classes, a four-class network, several ways of combining their scores and several margins. Directly adding network logits sometimes gave the largest scores to competing sounds. The penalties retained useful evidence at ordinary thresholds while limiting that failure. The 482 positive training events came from 51 children. Only two training children contributed stridor. Reusing these children to develop the method can favor it even under nested validation.

## Cutoffs and patient separation

Each [validation](../replication/validation.py) split balances positive and negative event counts by assigning whole children. Keep the ICBHI and HF training supplements fixed throughout. The earlier study also withheld some ICBHI training patients when estimating its cutoffs. The following checks measure a new calibration procedure.

1. Hold out one of five outer groups. Within the other four groups, refit every learned component on both a four-fold and a five-fold assignment. Each child contributes one held-out score per assignment. Fit cutoffs only on these two vectors. Refit on all the outer training children and score the held-out group. Repeat for all five groups.
2. For each model's ordinary cutoff, maximize the lower of the two pooled F1 scores. Break ties in favor of the highest cutoff. For the nested reference strict control, maximize the smaller number of detections subject to at least one detection and no false calls in either assignment. Again take the highest tied cutoff.
3. For the challenger strict cutoff, find the largest negative score across both assignments. Among events that score at least zero in either, take the 75th percentile of the absolute score differences. Add this margin to the largest negative score. Require the cutoff to be strictly above the negative maximum and at least the ordinary cutoff. If the margin is unavailable or either assignment has no detection at this level, the strict rule makes no calls. This empirical margin gives no statistical guarantee.
4. For final calibration, use the five outer score vectors joined in original order and a new four-fold pass on all training children. Apply the same procedure to the challenger. For the actual later comparison, use the original published cutoffs for the reference. Refit all models on the full training data. Use inclusive comparisons at each fixed cutoff. All remaining events count as negative.

## Evaluation and interpretation

The primary population is **all eligible 2023–2025 events pooled in their observed proportions**. Also report each year separately. Lock the source code, cohorts, earlier reference, environment, cutoffs and fitted parameters in the training record. Verify the content receipt and refitted weights. Use only event boundaries from the annotations during prediction. Save the fingerprints of unrounded scores and decision masks for every year before joining event types. No cutoff search, refit based on outcomes or selection of a favorable year is allowed.

- For the reference strict rule, one false call disproves zero observed errors here. No calls gives undefined precision. Report the challenger's strict precision, detections, misses and whether it detects more than the reference strict rule.
- Compare the two ordinary rules on the same events. Report changes in accuracy and recall regardless of direction. Require both paired 95% interval lower endpoints above zero to call the joint gain clearly supported. These are marginal intervals, without a simultaneous confidence guarantee.
- The full numerical goal for **one rule** requires more detections and more correct classifications than the reference ordinary rule, at least one true call, and zero false calls. Also check the 99% target with integer counts. Never combine the precision of one rule and the recall of another.
- Report counts, call fraction, precision, recall, specificity, F1, accuracy, average precision and ROC AUC. Include the always-negative accuracy, errors by event type, children called, children with any false call, affected children entirely missed, concentration of detections and mean recall with equal weight per affected child.
- Use 10,000 paired whole-child bootstrap draws, seed 42, sampling within each year and carrying all of a child's events together. Report percentile intervals, omitting draws lacking either truth class and omitting undefined precision values. Suppress precision intervals when either type of call is absent and suppress paired precision intervals if either side is at a boundary. The training check conditions on the fitted predictions.
- Give exact one-sided 95% binomial upper limits on the fraction of called children with any false call. This assumes independent children at equal risk. It does not bound event precision. Small numbers of calls cannot establish safe performance on future children.
