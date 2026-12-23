# What we tried after the main results

**None of these ideas reached zero false calls at the recall of the transfer model.** They are exploratory experiments on the 77 ICBHI training patients, with 4,025 cycles and 786 annotated wheezes. The 49 test patients were not used, so the [main results](../README.md#results-on-49-test-patients) are unchanged. The models predict expert sound annotations and have no clinical use.

## Models compared at the same calibration rule

Each candidate had to find at least as many wheezes as transfer in two checks. The first holds out groups of patients. The second holds out a recorder and everyone who used it. In both, the cutoff was the highest one that found at least 85% of wheezes in inner folds of the fitting patients. Cells show wheezes found / false calls.

| Idea | Held-out patients | Held-out recorders |
|---|---:|---:|
| **Transfer, the reference** | **672 / 178** | **668 / 194** |
| Extra acoustic measurements | 661 / 181 | 637 / 152 |
| Attention across the recording session | 668 / 184 | 609 / 216 |
| Training penalty based on other recorders | 658 / 232 | 621 / 270 |
| Frozen AudioSet transformer features | 664 / 169 | 642 / 154 |
| Correction for recurring background sound | 671 / 166 | 662 / 186 |
| Separate wheeze output for each dataset | 674 / 190 | 667 / 167 |

**Fewer false calls usually came with missed wheezes.** The separate-output network had 27 fewer false calls on held-out recorders and one fewer detection, but 12 more false calls on held-out patients. Choosing the better check afterward would overstate the result.

**Zero false calls did occur at stricter cutoffs, with much lower recall.** For example, the separate-output network made no false calls on held-out patients while finding 244 of 786 wheezes. The same rule made three false calls on held-out recorders.

## Ideas stopped before a full comparison

| Idea | Why it stopped |
|---|---|
| Use the order of breaths | True order predicted the labels better than all 20 shuffled orders, but ranked wheezes worse. With the best possible cutoffs, chosen using the answers, it needed 181 false calls for 672 detections. Transfer needed 136. |
| Compare simultaneous microphones | It ranked a marked channel above an unmarked one about 60% of the time. The plan required 75%. |
| Use sound above 2 kHz | Only 303 of 3,569 eligible cycles passed the audio check. |
| Insert wheezes into other recordings | Only five recording dates had enough clean examples. The plan required eight. |
| Use audio to resolve conflicting annotation files | The check wrongly flagged 6.48% of control sessions. The limit was 5%. All original labels were kept. |

## What this suggests

- **Cutoffs alone cannot reach the goal with the transfer scores.** With the best cutoff for each patient fold, chosen using the answers, transfer finds at most 367 wheezes before its first false call. It needs 672.
- **The same patients have now informed many experiments.** Another attempt could look better by chance. The two checks also reuse the same cycles, so they are not independent confirmations.
- **More varied evidence would help most.** The Littmann 3200 supplied eight negative training cycles from one person, compared with 357 negative test cycles. Useful next data would include more patients on each recorder and several expert annotations of each recording. A final rule should then be tested once on new patients.

These experiments were run from local working files that depend on private per-cycle data. Their code is not part of the public reproduction steps.
