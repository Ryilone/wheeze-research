# From one breathing cycle to one score

*ICBHI-only detector. The [transfer experiment](transfer.md) uses the same patient split and introduces separate decision rules.*

A wheeze often sounds musical. In a spectrogram, a sustained tone can form a narrow line that changes pitch over time. In the waveform, the same tone produces a repeating pattern. The detector looks for both kinds of evidence. Other sounds, including speech and equipment noise, can produce similar patterns.

## Input

The [loader](../wheeze/data.py) converts signed mono PCM to floating point, resamples each recording to 4 kHz with a polyphase anti-aliasing filter and rounds expert boundaries to the nearest sample. Each segment includes the start and excludes the end. Crackle and wheeze flags stay separate from the waveform transforms. The detector needs the cycle boundaries in advance.

## A first experiment on CPU

The [logistic baseline](../examples/baseline.py) treats each cycle separately. The [feature extractor](../wheeze/features.py) slides an 80 ms window forward by 20 ms at a time. In each of four frequency bands between 100 and 1,600 Hz it measures three things.

- **Energy** measures how much of the signal power falls in that band.
- **Peak contrast** measures how far a narrow peak rises above its neighboring frequencies.
- **Ridge strength** averages nearby peaks over seven windows, spanning 200 ms. A tone can drift slightly in pitch and still score highly.

The mean, standard deviation and 90th percentile of each measurement give 36 values per cycle. To see why the ridge can help, run this example after [setting up the CPU environment](../README.md#train-from-scratch). It uses the two synthetic signals in the README and needs no data download.

```bash
python - <<'PY'
from examples.spectrogram import example
from wheeze.features import features

for label, samples in zip(("background", "with tone"), example()):
    row = features(samples)
    print(label, round(row["energy_400_p90"], 2), round(row["ridge_400_p90"], 2))
PY
```

In the 400–800 Hz band the 90th percentile of relative energy changes from −2.34 to −2.08 dB, while the ridge measure rises from 7.13 to 10.80 dB. The narrow tone stands out more clearly against nearby frequencies than it does in the total band energy. A whistling fan can have the same effect.

For the real experiment, [model selection](../wheeze/model.py) compares the 12 energy features with all 36 features at four strengths of regularization. Within each of five folds the scaler and class-balanced logistic regression see only the fitting patients. The best average precision on pooled validation predictions was 0.420 using energy alone and 0.659 using all features. After choosing the feature set and penalty, the code maximizes F1 on the same predictions, breaking ties in favor of a higher cutoff. It then refits on all training patients. The [saved results](../reports/metrics.json) show how much average precision fell on test patients, to 0.327.

The later ICBHI ensemble uses a different periodicity classifier and two spectrogram networks. The standalone logistic model remains the baseline for comparison.

## Periodicity

The [periodicity branch](../wheeze/periodicity.py) analyzes 96 and 128 ms Hann windows every 20 ms. For each window it filters the power spectrum into ten overlapping bands centered from 90 to 1,200 Hz. The inverse Fourier transform of each filtered spectrum gives the band's circular autocorrelation. Peaks away from zero lag indicate repeating structure.

The extractor normalizes for energy and discounts stationary tones. It summarizes the strongest periodicity over time, including variants that discount low pitches or cycle edges and account for aperiodic energy. Three combinations of window length and filter width produce 54 values.

A standardizer fitted on the training rows gives a vector `x`. The classifier also receives `tanh(mean(x)) × tanh(x / 2)`, so the effect of each summary can change with overall tonal strength. A regularized logistic regression fits these 108 inputs. For a training subset with size `n` and wheeze prevalence `p`, the L2 coefficient is `n × p × (1 − p) / 4`. The branch rescales its decision scores using the **training** mean and standard deviation, targeting a mean of −1.5 and a standard deviation of 2.8. This brings the scores close to the scale of the two neural networks.

## Spectrograms

Both [spectrograms](../wheeze/spectrogram.py) use 80 ms Hann windows and the same 96 frequency bins from 62.5 through 1,250 Hz. Each view divides its magnitudes by the maximum for the current cycle before extracting the channels.

| View | What the channels show | Time axis |
|---|---|---|
| Contrast | Log magnitude relative to the cycle's smoothed average spectrum and to neighboring frequencies | 20 ms hop, interpolated over 160 frames |
| Compressed | Local peaks above the stationary background, energy relative to a moving envelope and concentration within a frequency neighborhood | 15 ms hop, centered with zero padding to 224 frames or pooled by local maxima when longer |

The contrast view gives every cycle the same width. The compressed view preserves the original time scale for most cycles. Its pooling step retains peaks throughout long segments. Padding and interpolation can still carry information about duration. The validation report includes the average precision of a simple classifier using only cycle duration.

Each view has its own small [convolutional network](../wheeze/network.py). Six convolution blocks use batch normalization and SiLU activation. Two max-pooling stages reduce resolution. A final convolution produces local scores. Log-mean-exp pooling emphasizes strong responses across frequency and time, which lets a short event influence a whole cycle's prediction.

| Training setting | Contrast | Compressed |
|---|---:|---:|
| Trainable parameters | 72,737 | 73,137 |
| Seed | 123 | 145 |
| Peak learning rate | 0.0025 | 0.002 |
| Weight on positive examples | 2.5 | 2.0 |

Training uses weighted binary cross-entropy, AdamW, batches of 96, time reversal, random gain and additive noise. It runs the first 12 epochs of a 14-epoch one-cycle learning rate schedule. Inference averages scores from epochs 6 through 12, each in both time directions. This window stays fixed for every fit.

## Combining evidence

The [cycle score](../wheeze/detector.py) uses 50% periodicity, 25% contrast and 25% compressed evidence. The cycle-only comparison stops here and learns its own cutoff on the training patients.

The full [context calculation](../wheeze/context.py) uses a group of recordings as a proxy for a session. The key comprises patient, recording index, acquisition mode and device. Microphone locations can differ. Exact matching cycle boundaries identify potentially simultaneous channels only in multichannel recordings. The filenames determine which scores may be combined. None of the fitted acoustic models receives the patient number, device, body location or diagnosis.

For local score `z`, compute the following four quantities.

- The cycle contributes its own score.
- The recording contributes its mean score.
- The session contributes `logit(mean(sigmoid(z − 0.8))) + 0.8`. Averaging on a bounded scale limits the effect of extreme scores.
- Aligned channels contribute the largest score for the same time interval. A cycle without a match contributes its own score here.

The pooled score weights those quantities by 45%, 15%, 30% and 10%, respectively. A second step checks whether strong evidence recurs in other breaths. Map the local scores to `sigmoid((z − 2) / 0.5)`. Let `f` and `s` be mean mapped evidence among other cycles in the file and session. The session excludes co-recorded channels of the same breath. An empty comparison group supplies neutral evidence of 0.5.

```text
adjustment = 1.5 × clip((pooled − 1) / 2, 0, 1) × (f + s − 1)
final score = pooled + adjustment
```

All weights, offsets and smoothing choices were developed on training patients. These are heuristic scores with no probability interpretation. Context can strengthen recurring artifacts or weaken an isolated wheeze. A prediction may change if another recording from the same session becomes available. The pipeline therefore evaluates complete recording groups offline and does not simulate live monitoring.

The [evaluation protocol](protocol.md) describes how the training scores determine the decision cutoffs and how performance is assessed.
