# Do sustained tones help on smartphone recordings?

[Overview](../README.md) · [Source](https://doi.org/10.5281/zenodo.22676591) · [Paper](https://doi.org/10.1038/s41597-026-08805-9) · [Model](../smartped/model.py)

This is a separate whole-recording experiment for research and education. The target is an annotator consensus about whether a wheeze is audible anywhere in one recording. It cannot determine whether a child has a disease. ICBHI labels individual breathing cycles, and SPRSound labels sound events. We report these three tasks separately.

## What we decided in advance

The public paper and archive metadata informed this design. Before opening the cohort we wrote the main decisions locally and recorded the SHA-256 of that note, `22efce27fc6d26c525041f3e68a4f0cd95994917235e1e7593ba3ca45005d66c`. Earlier ICBHI and SPRSound outcomes were known. They informed the choice of sound features and the caution about false calls. No SMART-Ped recording had entered those studies. No earlier study's model or training data enters this experiment.

Input checks can inspect the schema, folds, file and participant totals, decode the signals, check both classes are present in each fold and screen for duplicate recordings. The [feature code](../smartped/tracks.py) was developed on synthetic signals. We record the complete code, protocol and input fingerprints before computing any predictions on SMART-Ped. Local fingerprints identify bytes and do not prove when results were first seen.

- **Primary comparison.** Does adding tonal tracks and trees find more annotated wheezes and classify more recordings correctly than a logistic model of periodicity? Require a strict increase in both counts.
- **Precision comparison.** Does the strict rule make at least one correct call with zero false alarms across all five folds? Flag results from fewer than ten children receiving calls as sparse. A rule with no calls misses every wheeze and has undefined precision.
- **Joint goal.** Check the same two improvements together with 100% precision for each decision rule. Also check the earlier 99% goal by requiring TP ≥ 99 × FP and TP > 0. A high precision for one rule cannot be combined with a higher recall from another.

Use every one of the 1,500 released recordings from all 209 children in the five published participant folds. Each recording must appear exactly once in evaluation. Each child belongs to just one evaluation fold. Use the final wheeze flag in the recording sheet even if one rater could not assess quality. Crackles with wheeze are positive. Crackles alone are negative. Keep the short recording. Never choose another fold assignment or a subset based on the outcomes.

## Input checks before fitting

Use the [checksum-verified archive and workbooks](../smartped/fetch.py). Match each row of `recordings_metadata` by `ID` and `File_name` to the folder and basename in the ZIP, ignoring directory entries and macOS sidecar files. Use only `ASWz` for the outcome. Check the technical metadata separately by file name. Keep the order of the recording worksheet. Use the original five test columns, check their training complements and require both classes in each fold. In order the held-out sizes are 39, 43, 42, 40 and 45 children and 298, 294, 304, 301 and 303 recordings.

Every recording has a nonstandard WAV length. In 1,010 files both the RIFF and data lengths claim 44 more bytes than are present. In 490 files both lengths imply 44 fewer bytes. The [reader](../smartped/data.py) uses the smaller of declared and available PCM sizes, without adding samples. This agrees with the source worksheet's sample count, sample rate, mono format and duration within 10 microseconds for **all 1,500 files**. No payload began with a second RIFF header. Both the decoded 16-bit PCM streams and the resampled streams had unique SHA-256 digests. An additional preflight checked for shared interior blocks across children at offsets of zero and 22 samples. It found no matches among the 4,096-sample blocks containing more than eight distinct byte values. These checks cannot detect every near-duplicate.

## What the classifiers hear

Scale signed 16-bit samples by 1/32768 and resample the complete mono WAV to 4 kHz with a polyphase filter. Use one file at a time, with no context from other recordings. Patient identifiers only define splits, group calibration errors and support the evaluation. The acoustic models have no clinical, demographic, phone model, site or filename predictors. Recording duration and equipment can still affect the sound. A separate format control uses a scaled logistic model on log duration, sample rate and bit depth. It supplies ranks only.

**Baseline.** Use [54 periodicity summaries](../wheeze/periodicity.py) over the entire recording. Standardize within the fitting set, add interactions with overall tonal strength and fit L2 logistic regression. Use its linear predictor. Set the penalty coefficient to one quarter of the sample size times the population variance of the training labels.

**Primary.** Add 20 summaries from narrow peaks in a short-time spectrum. A wheeze can produce a sustained tone that changes pitch. A fan or a child's voice can do the same. These summaries measure the strength, duration and recurrence of tracks, their relation to other tones and background energy, and the presence of transients and persistent lines.

1. Use an 80 Hz high-pass filter and a 128 ms Hann window every 20 ms. Compare power in dB with the median over 65 frequency bins, about 250 Hz. Reflect the spectrum at 100 Hz for that comparison. Reduce the contrast by up to 6 dB where the 20th percentile over time indicates a persistent line.
2. Between 100 and 1,600 Hz link local contrast peaks of at least 10 dB, with at least one hundred-thousandth of the maximum in-band power for the file. The first in-band bin must also have at least as much power as the bin just below it. Expand by two frequency bins per side and close gaps of up to two time steps. Keep connected tracks covering six or more steps with a peak of at least 14 dB. For each track measure the prominence of the strongest peak per occupied frame. Discount the score for simultaneous harmonic series, one cue for speech or crying. A second episode needs at least 400 ms separation between its closest frame start and that of the strongest episode. Track lengths count 20 ms steps including closed gaps. Overlapping windows prevent a direct interpretation as sound duration.
3. Standardize these features within the fitting set. Clip to ±4 and multiply by the square root of 108/20 before appending to the baseline's 108 expanded inputs. Refit logistic regression with the same penalty. Separately fit 384 extremely randomized trees on the 74 unexpanded inputs. Use the square root feature subset, at least three rows per leaf, seed 42 and one worker. Average the new linear predictor and the logit of the tree probability after clipping the latter probability to [1/768, 767/768].

In early synthetic checks the median window near the high-pass boundary exaggerated low-frequency noise. We reflected the lower boundary and raised the required peak contrasts from 8 and 12 dB to 10 and 14 dB before the real study. A synthetic 95 Hz tone still produced a false peak at the lower edge, which prompted the adjacent-bin power check. We also compare pitches with the lowest observed line when counting non-harmonic tones. Comparing every pair had classified the second and third harmonics of the same tone as independent pitches. A missing fundamental can still confuse this check. The fraction of samples near full scale is measured after resampling and can differ from original clipping. Synthetic tones check signal processing. They cannot establish whether a model detects genuine wheezes.

A strong steady tone can dominate the episode count. Harmonics above 1,850 Hz do not count toward the voice discount, so a high-pitched cry can escape it. A brief impulse can affect several successive windows.

## How a decision is made

For each outer fold, hold out one other fold for calibration and train on the remaining three. Repeat for each of the four possible calibration folds. The training, calibration and evaluation sets for each fit have no child in common. The same model with two folds excluded works for both orientations, so ten distinct fits suffice per method. Neither scoring nor normalization depends on the other people in the evaluation batch.

- For baseline and primary separately, pool the four calibration sets and select the highest cutoff maximizing F1. The test score is the median of the four predictions for that recording. Predict wheeze at or above the cutoff. Do not fit another model after calibration.
- For a strict call, require a primary call and **four** additional checks. In each calibration set find each child's maximum primary score on negative recordings only, omitting children with no negatives. Let H be the highest of those maxima and L the fourth highest. Require the corresponding fitted model's score for the test recording to **exceed** H + (H − L) / 2. One failed check, or fewer than four children supplying calibration negatives, means no strict call.

This margin gives some protection against a high-scoring negative outside the calibration range. It can erase true detections. A single difficult example can move it. The models share training folds and their errors can be correlated. There is no distribution-free guarantee that they will all reject a new false alarm.

## How to read the results

Use pooled decisions across all 1,500 files for the confusion matrix, precision, recall, accuracy and F1. Also report the number of children called, reached with a correct call and receiving a false call, plus mean recall giving each child with wheeze the same weight. Rank within a common outer fold. Weight fold average precision by the positive count and ROC AUC by the number of positive-negative pairs.

Resample children within each outer fold with replacement 2,000 times using seed 42 and the same draws for paired differences. Keep predictions fixed. Omit undefined ratios. Suppress precision intervals at zero or one precision and when no calls are made, including paired intervals involving such a rule. Mark any equal interval endpoints as a limitation of the resampling. A model with zero detections, for example, has zero recall in every draw where recall exists. Count the folds with calls, folds disabled by insufficient calibration children and children with negative recordings. Include the accuracy of always predicting no wheeze and the weighted average precision of constant scores.

For the proportion of children with any false call give one-sided 95% exact binomial upper limits among those called and among all children. These limits assume independent children with common risk. Shared fits, development choices, hardware and site variation can make uncertainty larger. Children with only positive recordings have no opportunity for false alarms. The risk across all children can look small if the model seldom calls. Neither limit is a bound on one minus recording precision or on the probability that a future recording is classified correctly.

The study evaluates a procedure on previously collected, quality-screened data from one hospital. The five folds are dependent because they reuse training patients. The paper reports 85.9% agreement on wheeze presence where comparable annotations were available. Consensus labels remain uncertain. No changes based on the scores, and no selection of the best fold. Replays check computation only.

## Reproducibility

Use `python -m smartped --plan-sha256` to fingerprint this document, the two Python packages used for fitting, the dependency lock and the three input checksums. The fit requires this fingerprint and a new output file. The command requests one CPU thread before loading the numerical libraries. Treat a convergence warning as a failed run. Record fold counts and settings, pooled results and one digest of all outer scores and decisions. Keep recordings, labels and individual scores out of the public results. Exact score hashes can change with numerical libraries or hardware.
