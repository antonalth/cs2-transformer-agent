# Model6 mouse prediction on Dust II

## What we borrowed

- [Pearce and Zhu, Counter-Strike Deathmatch with Large-Scale Behavioural Cloning, §IV](https://ieee-cog.org/2022/assets/papers/paper_45.pdf) report that squared error averaged incompatible choices. They used uneven bins and chose the most probable mouse action to limit jitter. Model6 already had logarithmic bins, so the baseline keeps them.
- [OpenAI's VPT action mapping](https://github.com/openai/Video-Pre-Training/blob/main/lib/action_mapping.py) uses a camera activation choice and a joint camera grid. We separated these ideas into two experiments. The gated model splits stationary, negative and positive mass per axis. The joint model learns a full two-axis distribution per slot.
- [Frisson Labs' Syte report](https://www.frisson-labs.com/syte) describes predicting yaw then pitch inside a multi-tick plan. They measured accumulated camera error and found direct deltas more effective than a target-plus-offset representation. Their policy receives structured observations. Our 250 ms metric sums errors on prerecorded frames and cannot reproduce their interactive camera experiment.
- [The experimental csbot model card](https://chutes.b-cdn.net/astrangepotato/csbot) describes a cue from two consecutive frames alongside geometric mouse bins. We adapted our own [alignment analysis](../transformers/model6/alignment.py) into a causal input. Screen displacement also reflects walking, animation and scene changes, so it only provides evidence about camera motion.

## Method

The [pinned split](../transformers/model6/dust31.json) and four-GPU training settings match the [earlier mixed run](model6-benchmarks.md#pinned-snapshot-and-mouse-ablation). Each checkpoint gets 612 updates including 12 warmup updates. Each update uses seven rendered and one recorded four-second clip per GPU. This gives 1,253,376 observations per checkpoint at seed 6. The frozen DINOv3 encoder, causal policy trunk, sample order and optimizer settings stay fixed. All runs omit action history and audio. The heads have different parameter shapes, so their initial weights differ. We reuse the previous flat checkpoint as the control.

| Head | Distribution per 32 Hz slot |
|---|---|
| Flat | 33 X logits followed by 33 Y logits conditioned on X |
| Gated | Three directions including zero, with 16 shared nonzero magnitudes per axis. Y still conditions on X |
| Joint | 1,089 logits. Sum over Y for the X marginal, then select the conditional Y row |

The optional [motion input](../transformers/model6/motion.py) uses phase correlation on a tapered 192×128 central crop. A small MLP adds eight displacement and confidence features to the final decision representation. The first frame of a sequence or reset gets zeros. It uses no demo angles or future images.

The [decoders](../transformers/model6/mouse.py) use the most probable bin, the probability median, or the largest direction mass followed by that direction's median magnitude. Each decoder selects X first, and its own X conditions Y. Only likelihood scoring uses the true X. The median minimizes expected absolute error for a given scalar distribution. Taking two sequential medians need not minimize overall joint error.

The [evaluation](../transformers/model6/score.py) uses 128 held-out clips per source, with four OpenCS2 matches and two local matches. The local recordings and their renders use identical labels. The first observation is omitted. Raw mean absolute error (MAE) uses all 32,256 individual axis targets per source, before rounding or clipping the labels. The 250 ms error sums eight successive signed slot errors per axis, then averages their absolute values over overlapping windows. False motion uses stationary bins on the legacy subset of 15,903 valid keyboard slots. Turn sign counts a zero prediction as a miss for a true turn of at least one degree on an axis.

## Matched comparison

All rows here have 12.5% recordings. The recorded-video columns compare the original decoder to the median decoder. A zero-output control gives **0.6283°** per slot and **4.782°** accumulated over 250 ms on recorded video. It gets 0% of true turn directions correct.

| Head | Mode MAE ↓ | Median MAE ↓ | Median 250 ms ↓ | Turn sign ↑ | False motion ↓ | Median OpenCS2 MAE ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Flat | 0.6354° | 0.6276° | 4.770° | 5.5% | 1.3% | 0.6402° |
| Gated | 0.6409° | 0.6262° | 4.742° | 8.1% | 1.5% | 0.6385° |
| Joint | 0.6283° | 0.6283° | 4.782° | 0% | 0% | 0.6416° |
| Flat + motion | 0.6407° | 0.6302° | 4.531° | 29.0% | 6.7% | 0.6171° |
| Gated + motion | 0.6396° | 0.6296° | 4.543° | 35.1% | 10.1% | 0.6175° |

Turn sign and false motion use the median decoder. The joint model emitted zero throughout the two recorded matches under both mode and median decoding. Breaking the zero bin into a separate direction choice does little by itself. With motion, the gated model improved turn detection. Its direction-first decoder pushed turn sign accuracy to 55.1% but falsely moved on 33.3% of stationary axes and raised raw error to 0.7492°.

For the same local game states, flat plus motion with median decoding gave 0.6059° on renders and 0.6302° on video. The rendered advantage over zero nearly disappeared in the transfer. Baseline movement accuracy on recorded video was 38.63%, versus 40.13% with flat plus motion and 40.02% with gated plus motion.

## Speed on four RTX 5090s

| Model | Trainable parameters | Four-GPU training FPS | Single-view p99 | Five-view p99 |
|---|---:|---:|---:|---:|
| Gated | 79,051,315 | 19,127 | 2.60 ms | 3.49 ms |
| Joint | 80,038,972 | 19,073 | 2.62 ms | 3.55 ms |
| Flat + motion | 79,182,941 | 18,870 | 2.71 ms | 3.62 ms |
| Gated + motion | 79,150,643 | 18,848 | 2.71 ms | 3.62 ms |

The 600 timed updates include rendering, DINOv3, training, gradient synchronization and optimizer updates. All four ranks ended with identical policy weights. For latency we ran the four configurations concurrently, one per GPU, with fresh weights and resident RGB and audio. Times cover 250 synchronized CUDA graph requests including deterministic median decoding. Capture and game latency are excluded. Eager and captured logits matched exactly over 72 changing inputs including a partial reset and cache wrap. All four also passed a deterministic action comparison.

## Follow-up and decision

We retrained gated plus motion with four recorded sequences per GPU instead of one, at the same frame budget. It reached 19,334 FPS. Median decoding on video gave 0.6307° raw error, 4.644° accumulated error, 25.6% turn sign accuracy and 7.8% false motion. The 876 cached recorded examples were reused roughly eleven times each. Increasing their share did not improve transfer in this run.

**Use flat plus motion and median decoding for a closed-loop comparison.** Its 250 ms error is 5.3% below zero and 3.9% below the original mode decoder. Per-slot error was nearly tied with zero on one recorded match (0.6298° vs 0.6298°) and worse on the other (0.6307° vs 0.6268°). Gated without motion had the best single-step error but missed most turns. The existing defaults are unchanged. Next, compare recovery after perturbed camera angles and collect more unique, tightly aligned recorded windows. Only one training seed and two recorded development matches were used. These are exploratory offline results.

[Raw measurements](model6-mouse-results.jsonl) include training, latency and all 54 combinations of six checkpoints, three decoders and three observation sources. [Commands and live inference](../transformers/model6/README.md#mouse-models) describe the flags. Host checkpoints live under `tmp_model6/mouse/`. The recommended checkpoint is `flow_flat.pt`. The control is `tmp_model6/dust_exp/mixed31.pt`.
