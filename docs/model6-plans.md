# Model6 on Dust II with 250 ms plans

## Design

[Frisson Labs describes Syte's 16-tick training and eight-tick commitment](https://www.frisson-labs.com/syte) in its action decoder section. Our [planner](../transformers/model6/plan.py) adapts this timing to a pixel policy. It conditions on the Model6 decision token that summarizes available history. It uses two causal 384-wide decoder layers, six heads per layer and learned within-plan positions. Syte uses structured state, a separate history attention mechanism and a different action vocabulary. We retain two movement axes, seven binary controls, then horizontal and conditional vertical mouse bins. Equipment selection is absent.

We reparsed all 44 demos in the pinned experiment at 64 Hz. Grouping the tick labels back into pairs reproduced the old buttons and mouse arrays, validity flags, rounds, ticks and player IDs. A training clip has 64 observations and 256 control ticks. Each image starts a new 16-tick plan. Prediction starts from the preceding action, with idle at the clip boundary. Training uses the preceding recorded controls for later steps. Each valid target has equal weight within its loss term. The last three plans have 12, 8 and 4 targets. Windows stop at invalid POVs, gaps, death and round changes.

The ordinary planner and the masked variant each trained on 1,253,376 observations, using 612 updates with 32 clips per update. Seven clips per GPU came from direct rendering and one from a recording. The mask replaces all previous-action inputs in a randomly chosen 50% of plans with idle controls. Targets remain unchanged. Both runs use 81,781,999 trainable parameters plus 21,596,544 frozen vision parameters. Four RTX 5090s delivered 18,288 and 18,300 observation frames/s respectively over the 600 timed updates. The previous two-slot policy reached 18,870. All ranks finished each run with identical weights.

## Closed-loop procedure

The [CUDA adapter](https://github.com/antonalth/cs2model_cs2c_fork/tree/34045c6a4dc34ae479cfb9cdece7b332970d5fdb/src/model6) renders the current state via OptiX, passes only RGB to the policy, advances every tick with an individual action, then renders the new state. P8 commits eight ticks (125 ms), P4 commits four and P0 commits none. A new plan preserves the committed prefix and generates the remaining controls autoregressively. Once two or four ticks execute, the queue advances by that amount. Each fresh queue starts with idle controls. The 32 Hz test interleaves two visual histories with a shared control queue. Each history retains its 16 Hz training cadence. The legacy baseline splits each 32 Hz mouse delta evenly over two ticks.

The matched trials use 64 distinct starts on each GPU, seeds 6210–6213, repeated across settings. Each setting gets 256 ten-second free-roam episodes, 256 duels up to 30 seconds, and 256 ten-second 5v5 openings with a single controlled player. These openings do not establish full-round win rates. Statistics stop at termination. Some runs retained terminal lanes through the full benchmark duration. We report speed for the fixed-duration workloads with all lanes live. One observation includes rendering, encoder, policy and simulator. Aggregate rates use total work divided by the slowest rank time for that workload. They exclude loading, graph capture and warmup.

| Setting | Replan | Net displacement | Camera °/s | Duel wins / 256 | Free-roam observations/s | 5v5 observations/s | Slowest 5v5 p99 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Previous, sampled | 16 Hz | 380 | 54 | 2 | 13,547 | 5,312 | 52.4 ms |
| P0, sampled | 16 Hz | 345 | 62 | 1 | 11,223 | 4,938 | 56.8 ms |
| P4, sampled | 16 Hz | 311 | 95 | 1 | 11,988 | 5,043 | 56.0 ms |
| P8, sampled | 16 Hz | 287 | 126 | 0 | 12,662 | 5,151 | 55.0 ms |
| P8, sampled | 32 Hz | 284 | 120 | 0 | 13,766 | 7,626 | 35.7 ms |
| P8, temperature 0.8 | 32 Hz | 397 | 34 | 0 | 13,423 | 7,575 | 35.9 ms |
| Masked P8, sampled | 16 Hz | 298 | 97 | 2 | 12,614 | 5,125 | 54.4 ms |
| Masked P8, temperature 0.8 | 16 Hz | 447 | 29 | 4 | 12,105 | 5,044 | 55.7 ms |

Displacement and absolute summed yaw and pitch per second are free-roam diagnostics. Movement by itself can reflect walking into walls or spinning. In the 16 Hz deterministic P8 test the original planner stayed still throughout free roam. Masking restored movement, but deterministic controls still produced only 0.25°/s of camera movement. Fully sampled P8 spent about 8% of its time near the pitch limit. The slower 16 Hz replanning interval allowed the 64-lane batch to fit into the 62.5 ms observation period at p99. At 32 Hz the same batch exceeded 31.25 ms during the opening.

## Recorded validation

With the same 128 held-out video clips, each policy feeds back its own controls while images remain fixed. We exclude the first 250 ms and measure the remaining 64 Hz targets. The old deterministic baseline had 4.57° accumulated 250 ms error per axis. The deterministic P8 planner matched idle at 4.83°. The sampled P8 planner gave 13.31° versus 6.01° for the sampled baseline. Prefix masking improved the sampled P8 error to 12.34°. At temperature 0.8 the masked P8 result improved to 7.32°. These results corroborate the excess turning in the simulator. The earlier [mouse benchmark](model6-mouse.md) used different tick grouping and a shorter startup exclusion.

## Verification

A known camera command changed the view in every environment. Repeating the seed reproduced the initial pixels. For a separate Dust II parity check we compared CPU simulation against the production adapter in all three modes using 16 starts, both two- and four-tick call boundaries and up to 128 native ticks. Across 4,608 boundary comparisons we saw zero differences in controlled position or angles, cumulative reward, done or winner. This is a bounded test. The [earlier upstream discrete-action discrepancies](model6-benchmarks.md#simulator-status) remain unresolved. These experiments use continuous one-tick steps. They involve neither PPO nor a live CS2 client.

## Confirmation and recommendation

**The planner did not establish a win-rate advantage.** We took the best exploratory setting by duel wins (masked P8 at temperature 0.8, 16 Hz) and repeated it against the sampled baseline with seeds 8440–8443, 128 starts per GPU. Both won **1 of 512**. The first 4 versus 2 wins among 256 starts were too few to distinguish improved play from noise. These are simulated duels with a single training seed. Faster execution does not imply a stronger policy.

For a separate latency check we ran masked P8 at 32 Hz with 32 lanes per GPU. The four GPUs sustained 4,830 observations/s in 5v5 openings, with a worst-rank p99 of 28.46 ms versus the 31.25 ms period. Free roam reached 10,568 observations/s. This smaller run won 1 of 128 duels and reused a subset of the confirmation seeds. Use 32 lanes per GPU for this 32 Hz timing configuration. Keep the two-slot control for subsequent comparisons. A useful next test would vary recent control history independently of the image to measure how much the planner depends on its own previous actions.

[Reproduction commands](../transformers/model6/README.md#250-ms-plans-and-native-closed-loop-evaluation) · [Per-rank and validation results](model6-plan-results.jsonl)

The data file labels the 16 Hz initial sweep as `paired`, the lower-temperature follow-up as `temp`, and the 32 Hz sweep as `cadence`. `masked`, `confirm` and `fast` use the masked planner. `base` always means the original flat head with causal screen motion. The initial paired logs predate the optional two-tick stride and use four ticks per observation. Later duel runs checked every 64 observations for all lanes being terminal and stopped early. Avoid comparing padded duel throughput across these settings.
