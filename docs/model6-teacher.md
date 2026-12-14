# Structured teacher in cs2.c

**The mixed teacher learned to win short simulated duels while retaining most of its offline mouse accuracy.** It remains weak in skirmishes and unstable in 5v5 openings. This is a privileged state experiment. There is no pixel encoder, live game client or RL update here.

[Commands](../transformers/model6/README.md#structured-closed-loop-teacher) · [Measurements](model6-teacher-results.jsonl) · [Pinned simulator](https://github.com/antonalth/cs2model_cs2c_fork/tree/2d70c285ffbf5b57d974fabb62d306af188348f1/src/model6)

## Closed-loop confirmation

All policies used the same starting positions per lane on four RTX 5090s. Source state was read directly from the simulator every four ticks. The model's actions advanced the simulation at 64 Hz. The controlled slot was always 0. Evaluation used new seeds with different native bot profiles across lanes. We verified saved starting XY coordinates against the native reference and checked that collection and evaluation seeds were disjoint. Both training seeds are shown for the selected architecture.

| Policy | Duel wins / 4,096 | Skirmish wins / 2,048 | 5v5 opening displacement |
|---|---:|---:|---:|
| Native controller | 2,043 (49.9%) | 971 (47.4%) | 1,084 |
| Demo-only direct head | 4 (0.1%) | 317 (15.5%) | 907 |
| Duel specialist | 2,646 (64.6%) | 324 (15.8%) | 227 |
| Mixed teacher, seed 6 | 2,821 (68.9%) | 502 (24.5%) | 871 |
| Mixed teacher, seed 36 | 2,642 (64.5%) | 496 (24.2%) | 0 |

All duels and skirmishes terminated. A skirmish ends on controlled-player death even when the team outcome is unresolved. The numerator counts only wins credited before that end. This is not a full team win rate. In 5v5 we tested 128 ten-second openings per model with one controlled player. Displacement is horizontal straight-line distance from spawn, in map units. Seed 36 was stationary for every opening. Seed 6 moved but spent 24% of its time stationary. Neither result demonstrates competent team play.

The simulator is the standalone [cs2.c project](https://github.com/antonalth/cs2model_cs2c_fork/tree/2d70c285ffbf5b57d974fabb62d306af188348f1) using locally compiled Steam Dust II geometry, its own game logic and a [hand-coded controller](https://github.com/antonalth/cs2model_cs2c_fork/blob/2d70c285ffbf5b57d974fabb62d306af188348f1/src/game/bots.cuh). The native controller uses simulation state. The teacher gets all player records including occluded players. The two controllers have different observations and decision frequencies. Neither is Valve's official bot.

A major evaluation confound was explicit simulator reset. It always sets the episode counter to zero. Native behavior depends on that counter and the slot. With those defaults, replacing all controls by the native controller won **900/1,024** duels. With randomized profiles the native reference won **1,007/2,048** and then **2,043/4,096** on new starts. The optional profile change varies only the episode counter after reset. The counter never enters the model. Default-profile scores overstate performance in this particular setup.

## What went wrong with mouse prediction?

We evaluated 512 four-second clips from four held-out OpenCS2 matches and separately 128 from two held-out local matches. The local scores labeled `local_render` use the same states as recorded validation, without actually rendering. We exclude the first 250 ms from action metrics. Sign accuracy covers individual axis changes of at least 0.5° per tick. Drift is mean absolute accumulated error per axis over overlapping 250 ms intervals.

1. **The labels are internally consistent.** In OpenCS2, 98.9% of summed four-tick mouse changes matched the corresponding camera changes within 0.01°. The labels include a camera-punch correction. Rounding them to the action bins produced 0.19° drift. These checks do not establish that the estimates match raw hardware input.
2. **Recorded action history makes the prediction task deceptively easy.** Copying the previous recorded sign scored 98.6%. At lags of 4, 8 and 16 ticks this fell to 82.1%, 58.0% and 35.7%. Just 10.9% of evaluated axis ticks passed the 0.5° threshold.
3. **Errors feed back.** After removing the human prefix, the planner gets its own past predictions. In fixed-state evaluation, those predictions can disagree with the actual motion that generated the next state. In closed loop, an incorrect action changes that next state too.

| OpenCS2 state input, seed 6 | Turn sign | Drift | Turn rate |
|---|---:|---:|---:|
| True preceding controls at every tick | 98.5% | 0.57° | 41.4°/s |
| True preceding tick only at each 16 Hz boundary | 90.5% | 1.55° | 38.2°/s |
| Same boundary input with states shifted across clips | 88.7% | 2.40° | 45.6°/s |
| Restart each four ticks from idle | 85.8% | 1.75° | 42.2°/s |
| Planner with its own prior, P0 median | 26.1% | 7.31° | 32.3°/s |
| Planner with its own prior, P8 at temperature 0.8 | 27.9% | 7.29° | 31.6°/s |
| Direct four-tick head trained on demos | 93.1% | 1.77° | 35.6°/s |
| Mixed teacher, seed 6 | 93.0% | 1.92° | 33.1°/s |
| Mixed teacher, seed 36 | 92.5% | 1.85° | 36.2°/s |

Always predicting zero gives 5.07° drift. A direct continuous prediction can get the sign right with a tiny output. Seed 6 reached the 0.5° threshold on only 59.1% of qualifying turns. It scored 61.1% sign accuracy after an entire preceding frame with all four changes below 0.1° on that axis, versus 95.5% otherwise. Starting a turn is still difficult. On local held-out states it gave 92.8% sign accuracy and 1.82° drift.

We also replaced groups of the original demo planner's controls with the simulator bot's decisions on 2,048 varied-profile starts. P0 at temperature 0.8 won once. Substituting camera alone gave 192 wins, buttons alone gave 13, and both together gave 948. The all-native reference won 1,007. Substitution advances native random draws and bot state. The planner still remembers its own proposed controls. These interventions diagnose interacting errors and do not isolate independent causal effects.

## Is more data enough?

The pinned Dust II set has 94,768 disjoint OpenCS2 windows. Each update uses 28 of these and four from the same pool of 876 local training clips. The comparison below averages seeds 6 and 36. For each seed we retained the exact same initial 17,136 windows in the repeated-data condition and reshuffled those windows on subsequent passes. All models train the original autoregressive scene teacher. Mouse loss sums both axes' cross-entropies. The idle condition masks previous action embeddings, while earlier recorded action components within the same tick remain available.

| Updates | Unique OpenCS2 windows | Mouse loss, recorded prefix | Mouse loss, idle prefix | P8 drift at 0.8 |
|---|---:|---:|---:|---:|
| 612 | 17,136 | 1.721 | 3.106 | 7.87° |
| 1,700 | 47,600 | 1.586 | 2.881 | 7.74° |
| 3,400, repeat | 17,136 | 1.534 | 2.802 | 7.59° |
| 3,400, full | 94,768 | 1.529 | 2.796 | 7.28° |

Additional updates clearly helped. At equal compute the larger pool gave a small further benefit on this split. Local P8 drift went the other way, 6.74° on the repeated pool versus 6.95° on the full pool. Across the two initializations and P0/P8, neither 3,400-step setup won more than 3 of 1,024 default-profile duels per run. This comparison covers only one map and the pinned snapshot, not the entire archive.

**The type of data mattered.** With a direct head, 1,200 adaptation updates and seed 36 held fixed, the simulated duel demonstration counts 256, 2,048, 6,144 and 24,576 gave 15.4%, 39.5%, 62.4% and 55.7% wins on 4,096 varied-profile starts. The effect was not monotonic. With seed 6, the full duel set gave 66.3% after demo initialization and 66.2% from scratch. The simulation-only specialist's OpenCS2 drift deteriorated to 11.52°. At the same adaptation budget a fine-tuned autoregressive planner scored 36.1% using immediate median decoding and 3.0% with eight ticks committed and temperature 0.8. Since these change both commitment and sampling, see the matched `vary` runs for separate comparisons.

## Selected architecture and training

The original four-layer causal 384-wide transformer sees only current and past structured state. The mixed model adds four attention heads over the other live player records alongside the pooled scene embedding. A direct MLP predicts four 64 Hz ticks per observation, each with two continuous mouse deltas, two categorical movement axes and seven button logits. Training uses smooth L1 mouse error, absolute error on the signed four-tick sum, movement cross-entropy and button BCE. Inference uses deterministic outputs with no prior action tokens or commitment delay. The mixed teacher has approximately 6.72M parameters.

We initialized the trunk from the 3,400-update scene planner, then trained for 4,800 updates on 32 simulation clips and 32 demo clips per update with equal weight per source. Simulation data consisted of 24,576 default-profile duel episodes and 24,576 varied-profile skirmishes, with 1,664,215 valid ticks in total. The training controller supplied labels during collection only. All standalone scores use the learned policy without substitution. This is behavior cloning and supervised adaptation. The duel-heavy data and short training traces still leave substantial distribution shift.

Use the mixed seed 6 checkpoint for the next experiments and retain seed 36 to monitor instability. The next priority is longer multi-player training sequences and evaluation on states reached by the learned teacher. Check the five-player setting before using this as a general distillation target. Existing planner-logit distillation expects a different output format.

## Measurements and checks

The [JSONL file](model6-teacher-results.jsonl) contains per-run aggregates. The last digit of `final00` through `final23` is the GPU rank. The preceding digit selects duels, skirmishes or 5v5 openings. `base` uses identical seeds with the native bot. `score` and `train` cover data scaling, `check` and `off` cover demo diagnostics, `scale` and `ablate` cover default-profile simulation, `vary` and `mix` cover varied profiles, and `fresh` covers the demonstration count sweep. The later `choose`, `skirm`, `extra` and `extraPair` runs were exploratory and separate from final confirmation. Earlier runs without a `vary` field used the explicit reset default.

There were no mismatches in position, angles, reward, winner or termination across 4,608 CPU/GPU comparison boundaries in the existing continuous-control parity test. The tests also check streaming history, resets, permutation invariance, terminal padding and the sign of a known camera command. They do not prove simulator fidelity to Valve's implementation.

Reloading the mixed seed 6 checkpoint and repeating the final duel evaluation reproduced all four per-episode arrays byte for byte.
