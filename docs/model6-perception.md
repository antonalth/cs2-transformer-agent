# Where Model6 loses visual information

**Local motion is a measurable bottleneck in movement prediction.** DINOv3 also retains small spatial changes that are hard to recover from the policy's decision token. A second read from the patches barely changed behavior by itself. The strongest offline movement result used a small network to estimate the inputs of a frozen motion teacher from pixels. Camera control remains poor even when the teacher gets exact motion.

[Reproduction commands](../transformers/model6/README.md#perception-local-motion-and-structured-teachers) · [Aggregate measurements](model6-perception-results.jsonl) · [Previous planner and simulator details](model6-plans.md)

## Localizing small changes

For each recorded 320×240 frame, we chose one of 12 tiles uniformly, then added or subtracted 48 intensity levels in a disk of radius 3 or 7 pixels, with clipping. The center stayed at least eight pixels inside its tile. A probe predicts the tile from **one modified frame** with no previous images or controls. The paired reference alone compares the original and modified DINO features. Chance accuracy is 8.33%.

Each probe trained for 12 epochs on 14,016 frames from seven matches and saw 4,096 frames from two other matches during evaluation. Values average seeds 13 and 42, which change both the edits and the probe initialization. They reuse the same underlying frames. The original model's region experiments used larger images and a different task.

| Input and trained readout | Radius 3 | Radius 7 | Overall |
|---|---:|---:|---:|
| Frozen DINO patches, shared MLP and regional maximum | 73.8% | 92.4% | 83.1% |
| Frozen DINO patches, trainable 3×4 cross-attention | 71.4% | 90.4% | 80.9% |
| Frozen DINO patches, three trainable global queries | 8.3% | 7.6% | 8.0% |
| Original planner's three pooled tokens | 8.6% | 9.0% | 8.8% |
| Original decision token | 8.7% | 7.8% | 8.3% |
| Regional planner's 12 tokens before projection | 19.7% | 37.3% | 28.5% |
| Regional planner's final decision token | 9.6% | 11.1% | 10.3% |
| Paired reference, largest patch difference | 99.9% | 100% | 99.95% |

The [regional planner](../transformers/model6/policy.py) keeps the existing three queries and 64-frame temporal transformer. Its current decision generates 12 two-head queries, one per 5×5 patch tile. A linear projection adds their combined output back to the decision. The temporal cache stays the same size. This readout learned from action labels alone. In the explicitly supervised localization probe, the same regional attention mechanism uses a learned constant query and a shared per-tile scorer.

These are tests of what the chosen readouts can decode. The heads differ in spatial inductive bias and parameter count. Failure to localize an artificial mark does not establish that a feature contains no spatial information. The probes do not measure recognition of real players, visibility or strategic understanding.

## Behavior and the teacher

The pixel models trained from scratch with the same 612 updates, 1,253,376 observations, seed 6, 7:1 render-to-recording ratio, 50% masked action histories and 16-tick planner as the [previous baseline](model6-plans.md). Changing layer shapes changes initialization. The three structured controls used the same clip stream, masks and decoder architecture, with a four-layer 384-wide causal transformer and about 10.3M parameters each. They processed 146–149k states/s each on one GPU without any rendering. They use current and previous demo state only.

* **Motion** receives body-relative displacement, vertical displacement, crouch fraction, airborne status and two encodings of changes in each camera angle. First differences reset at clip boundaries.
* **Ego** adds absolute position, heading, pitch, team and health.
* **Scene** adds a sum of learned embeddings for other live players, including relative positions, team relationship, health and stance. This is privileged information even for occluded players. The representation omits inventory, sound, smoke and explicit visibility.
* **Distilled** trains the regional pixel planner with equal weight on recorded actions and the frozen motion teacher's predicted distributions. Both use identical prefixes and within-tick conditioning. Only the pixel planner runs at inference.
* **Grid** augments the regional planner's central phase-correlation cue with 54 overlapping 64×64 crops at stride 32. The wider motion MLP receives 440 values. The model still gets only pixels at inference. The grid run uses ordinary action supervision.

Recorded evaluation uses 128 held-out clips, including 8,192 frames from two matches. The render column uses the exact same scenes rendered in cs2.c. The last column uses 128 other clips from four OpenCS2 matches. The teacher gets the same state for both versions of each local clip. The estimated controls feed back into the planner, while images stay fixed. P8 commits eight ticks and samples at temperature 0.8. Each metric drops the first 250 ms. Movement measures the fraction of unambiguous ticks with both direction axes correct. Turn sign counts zero as a miss for human changes of at least 0.5° per axis. Drift is mean absolute accumulated error per axis over 250 ms.

| Model | Recorded movement | Turn sign | Drift | Turn rate | Matched render movement | OpenCS2 movement |
|---|---:|---:|---:|---:|---:|---:|
| Masked baseline | 23.5% | 29.8% | 7.32° | 28.1°/s | 23.7% | 24.0% |
| Regional | 24.1% | 29.7% | 7.14° | 26.0°/s | 24.9% | 25.2% |
| Distilled | 23.3% | 20.8% | 6.14° | 15.4°/s | 24.9% | 24.8% |
| Grid | 25.2% | 19.7% | 6.19° | 15.9°/s | 28.3% | 30.2% |
| Motion teacher | 31.9% | 21.7% | 6.45° | 21.1°/s | 31.9% | 32.8% |
| Ego teacher | 32.1% | 27.8% | 7.64° | 31.3°/s | 32.1% | 31.0% |
| Scene teacher | 32.8% | 18.2% | 6.56° | 21.2°/s | 32.8% | 32.8% |

Human camera movement was 40.7°/s. A stationary camera scores 4.83° drift. All sampled P8 settings above did worse than that stationary reference. On the grid model, increasing the sampling temperature to 1 restored 36.5°/s but raised drift to 7.64°. Distillation alone didn't recover the teacher's movement advantage. Extra scene features added little in this short run. More capable scene encoders or longer training could change that result.

## Does the trained policy use vision?

We cyclically shifted one entire feature stream by one clip across the recorded evaluation batch. This preserves order within a clip. The table shows summed cloning loss, lower is better. The two motion axes and two movement axes each contribute a categorical loss. The seven buttons contribute their mean binary loss. Within a tick, later heads still see earlier human labels. The idle condition replaces preceding action inputs with idle codes. These diagnostics measure reliance on features under a distribution shift.

| Model and prior actions | Intact | Shift visual features | Shift motion | Shift both |
|---|---:|---:|---:|---:|
| Baseline, recorded | 1.979 | 2.014 | 2.015 | 2.067 |
| Baseline, idle | 5.114 | 5.680 | 5.432 | 6.121 |
| Regional, idle | 5.105 | 5.810 | 5.439 | 6.283 |
| Grid, idle | 4.766 | 5.210 | 5.728 | 6.327 |

The baseline uses vision, especially when it cannot copy recent actions. The grid makes local motion particularly valuable. Its gain is larger on rendered clips, suggesting a transfer issue. Timing differences between recorded video and demo ticks could also affect the comparison.

## Recovering the teacher's inputs from video

We froze the motion teacher and fitted a small [regressor](../transformers/model6/recovery.py) on the 876 training clips. The model consumes four consecutive feature vectors and predicts all nine current motion features. It gets no demo state at inference. The grid includes the central crop. Each row averages two regressor seeds on the same recorded validation clips, with a fixed sampling seed for the action decoder. R² excludes the first observation. These are offline tests.

| Input to regressor | Forward R² | Sideways R² | Movement through frozen teacher |
|---|---:|---:|---:|
| Central crop | 0.13 | 0.13 | 24.0% |
| Baseline decision token | 0.36 | 0.23 | 27.7% |
| Regional decision token | 0.38 | 0.21 | 26.2% |
| Motion grid | 0.76 | 0.62 | 30.4% |
| Regional decision token plus motion grid | 0.81 | 0.66 | 30.7% |
| Exact motion reference | 1.00 | 1.00 | 31.9% |

The direct motion supervision recovers most of the teacher's movement accuracy with a substantial remaining camera problem. The next experiment should use supervised motion prediction as an auxiliary loss and keep the spatial tokens available to a separate localization head. Compare on more held-out recorded matches before scaling. The offline recovery experiment does not validate a streaming or closed-loop teacher.

## Closed-loop results and cost

Each policy used P8 at 16 Hz and temperature 0.8 on four RTX 5090s. In the first comparison each GPU ran 128 duels using seeds 8440–8443. We reused the masked baseline's previous results. We then ran all four pixel policies on fresh seeds 18740–18743 with 256 lanes per GPU. These are accelerated single-player simulation tests against built-in bots. They do not measure real-time latency or team play. All duels terminated within the allowed time. Saved starting XY coordinates matched across policies for every lane in both comparisons.

| Pixel policy | Training frames/s | Initial wins / 512 | Fresh wins / 1,024 |
|---|---:|---:|---:|
| Masked baseline | 18,300 | 1 | 2 |
| Regional | 17,946 | 2 | 3 |
| Distilled | 17,700 | 4 | 3 |
| Grid | 16,977 | 1 | 1 |

**No policy demonstrated a reliable improvement in play.** The offline movement improvements are worth pursuing, but none of the policies won even 1% of its duels. Rates are aggregate training throughput excluding startup, graph capture and warmup. The grid costs about 7% of baseline throughput.

The results file includes the initial runs under `confirm`, `regiontest`, `distilltest` and `gridtest`, with fresh runs under `hold-*`. For the initial baseline, select `p8-cool`. The additional `base-sample` setting refers to the older two-slot model. The probe seeds are `loc13` and `loc42`. State estimation uses `recovery` and `rec42`. The latter also evaluates the grid policy's decision vector. R² columns are forward, sideways, vertical, crouch, airborne, signed log yaw and pitch changes, then their tanh counterparts. The structured teacher's local scores appear under `local_render` because both local sources use the same underlying states.
