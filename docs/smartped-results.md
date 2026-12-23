# Detecting wheezes in smartphone recordings

[Overview](../README.md) · [Plan](smartped-plan.md) · [Data](data.md#separate-smartphone-study) · [Results JSON](../reports/smartped.json) · [Reproduce](#reproduce-this-study)

**The strict rule was right twice and missed 269 wheezing recordings.** Both calls matched the consensus annotation, for 100% observed wheeze precision and **0.74% recall**. Only two children received calls. The [precision criterion](smartped-plan.md#what-we-decided-in-advance) required just one correct call and no false alarms. Two calls are sparse evidence and cannot establish 100% precision on future recordings. Neither rule improved accuracy and recall together over the phone baseline.

This separate CPU experiment asks whether a **whole phone recording** has a wheeze anywhere in it. The original ICBHI study scores individual breathing cycles and the SPRSound comparison scores annotated events. No results or training examples are pooled across those tasks. All three predict sound annotations for research and education. None establishes whether a patient has a disease.

## What the models found

The five published SMART-Ped test folds cover **1,500 recordings from 209 children**, each child held out once. Of those recordings, 271 had a wheeze, with or without crackles. The other 1,229 count as negatives. The baseline fits a logistic classifier to periodicity features. The primary model adds sustained pitch tracks and a tree ensemble. For the tracks, zero-padding each 512-sample window to a 1,024-point transform gives 3.91 Hz bin spacing, so the 65-bin comparison covers about 250 Hz. The strict rule requires a primary call with exceptionally strong evidence in all four fits that exclude the child's fold.

| Rule | True calls | False calls | Misses | Correct negatives | Precision | Recall | Accuracy | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Always no wheeze | 0 | 0 | 271 | 1,229 | Undefined | 0.00% | 81.93% | 0.000 |
| Baseline | 188 | 207 | 83 | 1,022 | 47.59% | 69.37% | 80.67% | 0.565 |
| Primary | 181 | 184 | 90 | 1,045 | 49.59% | 66.79% | 81.73% | 0.569 |
| Strict | 2 | 0 | 269 | 1,229 | 100% on 2 calls | 0.74% | 82.07% | 0.015 |

The primary model found six wheezes the baseline missed and lost 13 the baseline found. It removed 39 false alarms and introduced 16. In total, it got **16 more recordings right** while detecting **seven fewer wheezes**. Always predicting no wheeze got three more recordings right than the primary model. Accuracy alone conceals this trade-off.

The strict rule removed all 184 primary false calls and gave up 179 of its 181 detections. It correctly classified only two more recordings than always predicting no wheeze. Its balanced accuracy was 50.37%, compared with 75.91% for primary and 76.26% for baseline. Beating baseline recall needed at least 189 detections. Neither 99% nor 100% precision was achieved together with both improvements.

## How often did the models reach a child with a wheeze?

There were 81 children with at least one annotated wheeze. A child can have both a correct and a false call. “Missed entirely” means no correct call on any of that child's positive recordings. The last column averages recall over the 81 children, weighting them equally.

| Rule | Children called | With a true call | With a false call | Missed entirely | Mean recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 133 | 61 | 108 | 20 | 59.17% |
| Primary | 120 | 59 | 93 | 22 | 56.83% |
| Strict | 2 | 2 | 0 | 79 | 0.72% |

The highest number of correct calls in one child was 13 for baseline and primary, and one for strict. Both children with strict calls had at least one negative recording. Observing no false alarms among two called children still gives a **77.6% one-sided 95% upper limit** on the proportion of called children who could receive any false alarm, assuming independent children and common risk. The upper limit across all 209 children is 1.42%. The second denominator includes 207 children with no calls, including all seven with no negative recording. Neither limit bounds the error probability of a single positive prediction.

## How sensitive are the results to the test fold?

Each cell under a rule gives **true / false calls**. All folds had enough calibration children to permit strict calls. Three produced none. We pooled the decisions before calculating precision.

| Fold | Children | Recordings | Wheezing | Baseline | Primary | Strict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 39 | 298 | 51 | 35 / 43 | 28 / 34 | 0 / 0 |
| 2 | 43 | 294 | 52 | 42 / 44 | 40 / 27 | 1 / 0 |
| 3 | 42 | 304 | 55 | 36 / 31 | 34 / 28 | 1 / 0 |
| 4 | 40 | 301 | 57 | 44 / 46 | 46 / 47 | 0 / 0 |
| 5 | 45 | 303 | 56 | 31 / 43 | 33 / 48 | 0 / 0 |

**The five folds cannot give five independent confirmations of strict precision.** Take any two folds, A and B. The [same model](../smartped/model.py) scores both after training on the other three. A false call in A requires a negative in A to outscore every negative in B under this model. A false call in B would require the reverse. Both cannot happen, even with a poor model. Strict false calls can therefore occur in at most one fold, which could still contain many errors. The two correct calls count, but the design limits what we can infer from the absence of errors.

We kept scores within each outer fold when comparing rankings. Average precision weights each fold by its positive count. ROC AUC weights by positive-negative pairs. Strict uses the primary model plus four additional checks, with no separate ranking.

| Score | Average precision | ROC AUC |
| --- | ---: | ---: |
| Constant | 0.181 | 0.500 |
| Duration, source rate and bit depth only | 0.239 | 0.575 |
| Baseline | 0.563 | 0.837 |
| Primary | 0.586 | 0.836 |

Primary had higher average precision and slightly lower ROC AUC than baseline. Recall fell at the fold-specific cutoffs. The format control scored higher than a constant score. These ranking differences have no uncertainty intervals. All recordings had 16-bit samples, so only duration and sample rate varied in that control. The acoustic models could also pick up recording conditions indirectly.

## Uncertainty and limitations

We resampled whole children within folds 2,000 times, pairing predictions on each draw. Below are 95% percentile intervals. Changes are **percentage points** for primary minus baseline.

| Metric | Primary interval | Change | Interval for change |
| --- | ---: | ---: | ---: |
| Accuracy | 78.67–84.55% | +1.07 | 0.00 to +2.14 |
| Recall | 58.43–74.23% | −2.58 | −6.05 to +0.69 |
| Wheeze precision | 39.64–58.33% | +1.99 | −0.16 to +4.34 |
| Mean child recall | 47.82–65.14% | −2.34 | −5.53 to +0.84 |

Every interval for a primary change includes zero. For strict versus baseline, accuracy changed by +1.40 points (95% interval −3.19 to +5.99) and recall by −68.63 points (−75.80 to −60.73).

The percentile interval for strict recall was 0.00% to 1.98%. In 253 draws strict made no calls. The other 1,747 draws could only repeat the two correct calls, so a precision interval would misleadingly suggest certainty. The [analysis](../smartped/analysis.py) suppresses it.

Folds reuse training children and each pair shares a calibration comparison. The binomial limits above illustrate sample size under an independence assumption that this design cannot establish. Resampling with predictions fixed omits uncertainty from fitting, calibration and model design. The [source study](https://doi.org/10.1038/s41597-026-08805-9) reports 85.9% inter-rater agreement on wheeze presence where assessable. The authors released only recordings passing quality review at one hospital. The results cannot establish performance on unfiltered phone audio, in a different setting or on a future patient. No cutoff or model was changed after seeing these results.

## Reproduce this study

For an offline check, run `python3 -m examples.verify_smartped` in the project root. The [verifier](../examples/verify_smartped.py) checks the study fingerprint, class counts, fold totals, rates, goals, rank weighting and binomial limits. It cannot reconstruct individual calls from aggregates.

To train from scratch, use the [small CPU environment](../README.md#train-from-scratch). Skip the ICBHI download for this independent example. Read the [data terms and recovery steps](data.md#separate-smartphone-study) before downloading about 975 MB. The ZIP stays compressed. The reference ran in 3 minutes 30 seconds with one CPU thread on an Apple M5 Pro, macOS 27.0 and CPython 3.13.13. Use the versions of NumPy, SciPy and scikit-learn pinned in [requirements.txt](../requirements.txt). The reader needs no spreadsheet application or PyTorch.

```bash
python -m smartped.fetch
python -m smartped --check-inputs
python -m unittest discover -p 'test_smartped*.py'
plan=0c2f6755b8cb7945d8dc4452d7dfa9dcfac2f2c9a919579bc8f036666ed3a519
test "$(python -m smartped --plan-sha256)" = "$plan"
```

The reference fingerprint above covers 56 source, requirements and protocol files plus three input checksums. Stop if the fingerprint differs when attempting a replay. Local hashes identify the files but cannot establish when anyone saw the data.

```bash
mkdir -p runs
out=$(mktemp -d runs/smartped.XXXXXX)
python -m smartped --expect-plan "$plan" --output-dir "$out"
python -m examples.verify_smartped --report-dir "$out"
cmp reports/smartped.json "$out/smartped.json"
```

The last command checks byte equality with the reference on the same environment. Different processors, package versions and numerical libraries can change model scores and the prediction fingerprint. The [report](../reports/smartped.json) stores a single digest over the unrounded outer scores and calls in worksheet order. It contains no recording names, individual labels or participant identifiers.

A second run from a clean source copy regenerated the full report byte for byte (SHA-256 `adc2ca0a94cf4c93193b66db097e53223fd59b2c1e4d7967c3facacaa77bd5a1`). A separate local implementation also matched all five folds' score medians and every call. It checked F1 with integer cross-products and the strict margins with exact fractions. Both runs use the same children, so the replay adds no independent evidence about generalization.
