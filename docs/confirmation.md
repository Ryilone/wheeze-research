# How the timed model detects wheezes

A high score for a whole recording can come from a tone that recurs throughout the session. The timed model asks a second question. During the part of the cycle that looks most like a wheeze, is there a matching oscillation at another microphone or at twice the pitch?

The [evaluation plan](confirmation-plan.md) defines the outcome criteria. This page explains the measurements and where the conclusions can fail. The target is a sound label on a known interval. The experiment does not establish a cause for that sound.

## What makes a prediction

| Input | What the model uses | What it cannot infer |
|---|---|---|
| Whole-cycle features | Periodicity and two spectrogram representations, plus a network trained with extra stethoscope recordings | When a high-scoring tone occurs |
| Time-local predictions | A sequence of 48 scores per sound type and a mask for real samples | Whether the tone came from the airway |
| Phase measurements | A second harmonic or a coherent tone on another simultaneous channel | Whether both microphones captured the same interference |
| Recording context | The distribution of scores and noise within the same recording and session | Whether the next patient will have similar recording conditions |

Start with [the transfer model](transfer.md) for the whole-cycle predictions. Its four branches remain intact so the run can reproduce that comparison. The timed model adds two more neural networks. One learns from ICBHI, HF_Lung_V1 and SPRSound. The other learns from HF_Lung_V1 and a subset of SPRSound training patients, so it has never learned the labeling conventions of ICBHI directly. Both networks share much of their training data. Agreement between them does not count as independent replication.

### From the waveform to time cells

1. Resample each recording to 4 kHz, then use the supplied boundaries to slice cycles or events. At prediction time the detector receives waveforms, boundaries and recording groups. Diagnosis, patient ID, recorder name and annotations of individual sounds are absent from its feature vectors.
2. The [image transform](../wheeze/event_images.py) takes 80 ms Hann windows every 20 ms. Each spectral bin is compared with its own quieter moments across segments of the same recording. Six channels describe intensity above background, local contrast, phase coherence, the amplitude envelope, spectral peaks and relative pitch.
3. Center short intervals in a 192-step image. Pool longer intervals over the entire duration. Map image positions back to samples. Cells containing only padding never enter pooling or confirmation. A valid cell can include some padding, and nearby pixels influence it through the convolutions. A typical interior cell spans 80 ms in a three-second cycle and about 160 ms in an eight-second cycle.
4. The [network](../wheeze/temporal.py) uses two-dimensional convolutions and pools along frequency while preserving time. It emits logits for wheeze, crackle, other musical sounds and breathing. Logits are uncalibrated scores. A value of two does not imply a particular chance of a wheeze.

### Which annotations supervise each head

The [target builder](../wheeze/timing.py) combines a binary segment loss with time-local targets. A local target is the fraction of real samples in a cell covered by the relevant tag. Unknown tags are masked out of the local loss. A separate training penalty discourages high wheeze scores on cells made entirely of padding.

- **ICBHI** supplies the original binary wheeze flag and, when consistent, separate wheeze and crackle timing. A mismatch disables the affected timing target for the whole recording. The flag is always retained. The [training annotation audit](../reports/annotation_audit.json) found 140 wheeze disagreements. Two patients accounted for 122 of them. This does not establish which annotation was correct.
- **HF_Lung_V1** supplies a window flag and local indicators for wheeze, rhonchi or stridor, and inspiration or expiration. Its local crackle head is unsupervised.
- **SPRSound** supplies only a segment-level wheeze target. The annotated interval says where to extract the event. The model makes no assumption that every sample in it is a wheeze.

The joint network visits each ICBHI fitting segment once per epoch for 14 epochs. Each batch includes up to 96 ICBHI segments, 96 HF_Lung windows and 48 SPRSound events. Supplemental examples are sampled with replacement. The reference network takes eight passes over the HF_Lung fitting windows, supplementing each batch of up to 144 windows with 64 SPRSound events. Both use seed 230, AdamW, a one-cycle learning-rate schedule and image augmentation. Predictions average the last six joint or four reference snapshots and both time directions, restoring the original order before averaging.

## How the three cycle decisions differ

**Primary.** [Background calibration](../wheeze/background.py) estimates how strongly the local transfer model would ordinarily respond to the observed periodic structure, harmonic evidence and external network score. A robust linear regression and a smoothed two-dimensional histogram are fitted on grouped predictions from training patients. At evaluation, each recording and its inferred session supply evidence about a common score shift. The estimate gives the recording 65% of the weight and the session 35%. Each estimate limits the effective weight of repeated cycles to five.

Remove the estimated shift from the transfer branches on their shared scale. Recompute the transfer score through its weakest-branch limit, before its recurring-evidence bonus. For each timed network, pool valid wheeze cells by log-mean-exp and combine with other breaths using the [session rule](../wheeze/context.py). The weaker of the two context scores sets a bonus of up to two points. A positive estimated shift reduces that bonus, reaching zero at a shift of one. These operations use the complete session, including later breaths. This is an offline experiment.

**Confirmed.** Start with a primary call. The previous transfer model must also clear its strict cutoff, or clear its high-precision cutoff while the joint network's context score reaches two. Require three consecutive valid cells with wheeze logits of at least two, each at least as large as the crackle and other-musical-sound logits. The central cell must coincide with the independent acoustic measurement described below.

**Strict.** Start with a primary call and require the earlier transfer model's strict cutoff. Use the same aligned acoustic evidence and additionally require a nonpositive wheeze logit on each side of the high-scoring run, in cells containing real samples. This describes a rise and fall in the network's score. The edges of the input can cause a low score even when a sound continues. The check can also discard a true wheeze that fills a cycle or crosses a boundary.

The [decision code](../wheeze/confirmation.py) makes every strict call a confirmed call and every confirmed call a primary call. Every other example receives a negative prediction. A stricter rule can increase the fraction of correct alerts while missing most of the labeled events.

### What counts as a matching oscillation

The [phase measurement](../wheeze/phase.py) checks the waveform separately from the neural networks. It searches for a peak that stands above its neighbors and its own background. A candidate pitch can move one 12.5 Hz bin per hop.

An intermittent motor can produce a distinct note at two sites and even a second harmonic. To limit this effect, compare phase differences between disjoint 80 ms analysis windows. A 16-frame span lasts 380 ms and supplies 12 overlapping comparisons. Represent each phase difference by a unit vector. If the length of their mean reaches 0.97, mask that frequency bin and its two neighbors for the span. Apply the same check when measuring harmonic strength for the primary rule and when computing the shifted controls. The original waveform stays intact. This test can suppress an actual wheeze with very little pitch variation. A moving tone or voice can still pass.

- The **harmonic** path checks whether the second partial follows twice the fundamental's phase over 16 frames. It can work with one microphone.
- The **simultaneous** path checks local cross-spectral coherence over an eight-frame path. It requires different microphone sites in the same multichannel session with exactly equal cycle boundaries. A missing partner contributes zero. A near-duplicate channel cannot corroborate itself, including a copied burst with changed gain or polarity surrounded by silence.

Assign a path to the time cell containing its midpoint. Use the stronger path at that cell. During training, shifting one component by half a cycle in time or by seven bins in frequency breaks the intended alignment. The cutoff must be at least 0.60 and strictly exceed both shifted maxima on a grid spaced by 0.10. Shared room sounds and voice harmonics can also pass this check. A short, steady tone can evade the 16-frame mask on either path. A path score averages the frame evidence, so a strong tone need not fill the whole path.

## Why the SPRSound check is separate

A previously unseen child in the same SPRSound collection supplies a new test of the timed network. The inputs are labeled events with different boundaries, patient ages, equipment and class definitions. The length of the annotated event can itself be informative. The transfer and microphone rules developed for ICBHI are absent. For each valid cell take the wheeze logit minus `softplus(other + 1)`, where `other` is the competing musical-sound logit. Pool with log-mean-exp. Use a primary cutoff selected for the worst training F1 across assignments and a strict cutoff selected for nonempty calls without training false alarms. Only the timed network and its own event cutoffs are tested here.

## What the validation numbers mean

The [training procedure](../wheeze/confirm_validation.py) evaluates five assignments of the same ICBHI patients. For a recorder holdout, exclude all training records belonging to any patient with a held recorder. SPRSound withholds whole patients in the corresponding number of fits. The ICBHI assignment names describe only ICBHI. Several runs can use the same SPRSound assignment.

First-stage predictions exclude each scored patient from that fit. The background model and decision cutoffs still use the combined training predictions. Scores on those rows describe **calibration**. They are optimistic as estimates of generalization.

The [nested check](../wheeze/confirm_stress.py) holds out each outer group again, fits the reference and the inner models without it, reselects cutoffs and scores the omitted patients. A missing rule in a fold makes no positive calls, with all missed positives counted. Even this procedure shares patients with model development. The full training run uses all fitting patients only after selection.

For each nested true positive from the two confirmation rules, compare the center with the strongest qualifying phase evidence against the training-only wheeze timestamps. Break ties by taking the earliest center. Record whether the annotation covers any or all of that midpoint cell. Compare this with moving the annotations forward by half a cycle and with averaging over every circular shift of the real cells, including no shift. These comparisons give each cell equal weight even though their durations can differ. Broad annotations make overlap more likely even with random timing. The check cannot tell whether the model found every wheeze in the cycle or which sound caused the decision.

For all nested strict true positives, including those without timing, count selected centers that need the first or last real cell to supply a low score. This count is an upper bound on detections that would be lost by forbidding those edge cells as low scores. A different center could still qualify.

The [uncertainty calculation](../wheeze/assessment.py) samples whole patients with replacement and keeps each person's cycles together. Paired changes use the same resampled patients for both models. It cannot measure uncertainty from a new training run, a different hospital or a changed annotation policy. If a rule makes no observed false calls, resampling cannot invent one. The report suppresses the resulting degenerate precision interval and separately describes how common *any false call per patient* might be under a binomial model. That is a different quantity from the probability that a predicted wheeze is correct.

See [data provenance](data.md) and [the evaluation plan](confirmation-plan.md) for the source definitions, selection constraints, paired comparisons and retrospective limits.
