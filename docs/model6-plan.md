# Model6 | From demonstrations to closed-loop play

Proposed plan for the four RTX 5090s, 14 December 2026

See the [measured replay, training and inference results](model6-benchmarks.md) and [pilot commands](../transformers/model6/README.md) for implementation status.

**The first milestone is a measurable gain in the private CS2 client.** Compare a single policy trained on demonstrations with the same policy after reinforcement learning in the simulator. The deployed policy gets pixels, its previous controls and, when available, stereo audio. Keep privileged state confined to training and evaluation. Defer joint control of five players until this works.

The project has two distinct risks. The recorded observations may be paired with the wrong actions, and a policy may learn simulator-specific behavior. Test both cheaply before committing to a large training run.

## What the evidence supports

| Evidence | Decision |
|---|---|
| In [Frisson's six-map experiment](https://www.frisson-labs.com/syte), one imitation agent with four Elite teammates won 40.8% of rounds. The Moving KL PPO branch reached 57.3%, but became much less likely to use utility. The lab used structured observations. | Compare the same checkpoint before and after PPO. Measure objective completion and behavior regressions separately from wins. The five-copy result is a different benchmark. |
| [CounterStrike-25K, section 4.2](https://arxiv.org/pdf/2612.01376#page=10) reports that a 600M visual model fine-tuned on over 4,000 hours still made no objective completions or damage in 15 short final trials. [Pearce and Zhu](https://arxiv.org/abs/2104.04258) showed that a much narrower CS:GO deathmatch task was tractable from pixels. | Start with one map and one reproducible task. Collect interactive evidence early. |
| In [our E117 synthetic experiments](../experiments_out/e117_generalization), average closed-loop angular error fell from 13.76° to 7.88° with DAgger, while offline cross-entropy worsened. The two-seed DART 0.05 average was 6.78°. | Test recovery after mistakes. These are synthetic results, so preserve a real-client transfer test. |

## 1. Establish a baseline and a trustworthy data path

**Make each benchmark reproducible with one command.** Save the configuration, dataset fingerprint, model hash, seeds, timing traces and per-episode results. Run benchmarks in Docker with timeouts and process checks. Keep Model5 unchanged as a control.

1. Inventory the untracked Model5, runtime and experiment code. Preserve source, configuration and a dependency lock separately from caches, data and checkpoints. Include a dirty-tree patch and untracked source hashes in run metadata. A Git SHA alone cannot reproduce E122. Keep the simulator pinned at `f871e70` and record any integration patches separately.
2. Load [E122 steps 514000 and 517195](../experiments_out/e122_decay/380M_30ep_17k/checkpoints/e122_decay_380M_30ep_17k) directly with the frozen encoder. The old feature cache is currently missing. Build a tiny replay set from raw recordings for comparison. Record the current live control and sampling settings before changing them.
3. Use the existing 206/52 demo manifest. Audit demo IDs for duplicates and related matches. Carve development matches out of the 206, keep the 52 as a final test after checking prior use, and group all POVs, rounds and overlapping windows from one match together. [Model5 hashes window names](../transformers/model5/dataset.py#L114), so its reported validation loss cannot establish unseen-match generalization. Give every sample a stable match, round, side, player and tick identity.
4. Build an alignment report on at least 100 clips spanning both sides, player deaths, transitions, idle periods and rapid camera movement. [Extraction](../dataset_generation/extraction/extract.py#L167) differences angles ending at tick t, [serialization](../dataset_generation/serialization/injection_mold.py#L384) combines t and t+1, and [the loader](../transformers/model5/fastloader.py#L130) starts the action targets at the current frame index. Measure screen motion against recorded turns over ±4 native frames. Check signs, units, key transitions, missing ticks, contradictory keys and player identity. Use independent event timestamps and controlled replay to resolve offsets. A low loss can reward predicting motion that already happened.
5. Define each observation cutoff from its timestamp. Audio must end by that cutoff. [Training](../transformers/model5/fastloader.py#L151) chunks audio forward from a window start, whereas [live inference](../inference/model5_runtime/runtime.py#L250) uses the most recent audio. Check for look-ahead and drift. Test that changing future audio, frames, labels or the final round outcome cannot change earlier logits. Start without outcome conditioning. Include an audio-present mask.

**Pass when** held-out matches are disjoint, sample identity and timing are verified, a small batch can be overfit, and replayed controls agree with observed motion within measured recording noise. Reproduce any mismatch on a fixture before fixing it. Do not rebuild the entire feature cache yet.

## 2. Prove the simulator in parallel with the baseline

The [source review](../cs2.c-audit-f871e70/README.md) covered the code. Performance and fidelity have not been tested locally. Use an isolated non-root build, a pinned OptiX dependency, private temporary storage and trusted local assets. Keep the existing private CS2 harness available as the reference.

- **First build.** Run the synthetic tests. Establish one real map before investing in training infrastructure. The [map compiler](../cs2.c/src/tools/map_compiler.cpp#L577) expects exported files such as `world.glb`. The [model compiler](../cs2.c/src/tools/model_compiler.cpp#L511) expects directories. The documented direct VPK commands do not match these interfaces. If assets are unavailable, continue the data and live baselines and use the synthetic arena only for integration tests.
- **Environment adapter.** Wrap the [batched CUDA API](../cs2.c/src/engine/cs2.h) with preallocated PyTorch tensors, explicit stream ownership, reset, step, terminal state and per-environment masks. Start with one GPU. Compare CPU and GPU trajectories, seeded resets, rewards, and identical replay. Auto-reset can replace terminal observations, so preserve the terminal metrics and distinguish timeouts from true terminal states.
- **Observation limits.** The [16 actor values](../cs2.c/src/game/bots.cuh#L293) mostly describe the agent itself. The 32 privileged values include hidden information. Use a small state-only control for reset, reward and throughput checks. For the visual experiment feed RGB to the actor and reserve privileged state for the critic. Test isolation by permuting critic inputs and checking that the actor's outputs stay fixed. The batched API has no stereo waveform. Simulate missing audio during cloning and retain real audio examples during RL.
- **Game modes.** [The source](../cs2.c/src/game/tick.cuh#L171) defines mode 0 as 1v1, mode 1 as 2v2, mode 2 as 5v5, mode 3 as free roam and mode 4 as full-map 1v1. The configuration comments disagree. [Only one player receives the external action](../cs2.c/src/game/tick.cuh#L352). Start with repeatable navigation and 1v1 tasks. Independent self-play and five controlled slots require extending the API.
- **Real throughput.** Sweep 1, 16, 64, 256 and 1,024 environments while memory allows. Measure physics only, physics plus observation, RGB rendering, actor plus simulator, then PPO including updates. Report agent decisions/s, simulated seconds per wall second, peak VRAM and resets/s. [The published benchmark](../cs2.c/src/tools/bench.cu#L228) times rendering alone.

**Start with a fixed-route recovery test.** On a shared map, choose spawn and destination zones from a frequently recorded route. Give each trial the same time limit and vary the initial orientation, input latency and starting offset within a fixed test set. Score arrival rate and time spent stuck. Use an independent goal detector for evaluation because [the simulator's free-roam reward](../cs2.c/src/game/tick.cuh#L460) pays for distance moved, so a loop can score well. Use goal progress and completion for the training task. Once policies recover reliably, move to paired 1v1 rounds with both sides represented.

**Pass when** a scripted baseline runs reproducibly on a real map, rewards match independent event counters, resets never carry over policy state or queued input, and movement, field of view, HUD, timing and appearance have been compared with the private client. A large mismatch blocks claims of transfer. Keep the simulator as a diagnostic tool if direct transfer is weak.

## 3. Build the smallest useful Model6

Add a package under `transformers/model6/`. Put timestamped observation and action definitions in `contracts.py`, encoders and policy in `model/`, demo and cache readers in `data/`, simulator and live adapters in `envs/`, and separate BC, PPO, evaluation and profiling entry points around the same policy. Avoid Model5's module-name collisions. Port the tested parts of [trainer.py](../transformers/model5/trainer.py), [fastloader.py](../transformers/model5/fastloader.py) and [streaming parity tests](../transformers/model5/test_streaming_parity.py). Keep the GUI outside the inference loop.

### Candidate actor

| Component | Starting configuration |
|---|---|
| Vision | Frozen DINOv3 ViT-S/16, 320×240, 16 observations/s, 300 image patches. Keep a 640×480 reference for small-object checks. |
| Fusion | Pool patches into three learned spatial summaries. Add a fourth decision token containing causal audio features, a missing-audio flag and optional past executed controls. Test against the existing 12-region pooling on the same features. |
| Temporal model | 12 dense blocks, width 768, 12 query and 4 KV heads, head size 64, SwiGLU width 2,048, RMSNorm, QK normalization, frame-based RoPE. Full causal attention over four seconds, 64 frames, 256 tokens. |
| Outputs | Initially two 32 Hz control slots per observation. Retain categorical movement groups, conditional binned mouse deltas and binary buttons. Give sparse events separate metrics and a loss budget. Mask unsupported controls and separate purchases from continuous gameplay. |
| Budget | Approximately 75.5M temporal matrix weights plus 21M vision and roughly 5–10M for fusion, audio and heads. Target about 102–107M total deployed parameters. Count actual weights at construction. The training critic is separate. |

The estimated BF16 KV cache falls from about **210 MiB to 3 MiB per player** before overhead, using two tensors per layer and the configured number of KV heads. A shorter context and fewer summaries can lose information. Compare four versus eight seconds and three versus twelve spatial summaries separately.

### Select vision and attention empirically

Use the locally cached [DINOv3 S and S+](https://github.com/facebookresearch/dinov3/blob/main/MODEL_CARD.md) as controls. Benchmark [Meta EUPE T/16 and S/16](https://github.com/facebookresearch/EUPE) at 6M and 21M, then [LingBot-Vision S/16](https://github.com/Robbyant/lingbot-vision) as a spatial-feature challenger. Use identical clips, normalization appropriate to each encoder, and the same small prediction head. Rank by small visible-player recall at fixed false-positive rate, localization error, motion prediction, batch-one p99 and batched throughput. Use verified labels from a small annotated set or [CounterStrike-25K](https://arxiv.org/abs/2612.01376) where masks are available. World positions alone do not prove visibility.

Borrow ideas from [Qwen4](https://huggingface.co/blog/qwen4) selectively. Its sparse attention can select up to 2,048 tokens, more than this entire context. Start with fused full attention. If history length or rollout memory becomes limiting, compare three Gated DeltaNet blocks per full-attention block at matched parameters and compute. Test recurrent-state reset and long-episode stability. Skip mixture-of-experts routing for this first model.

## 4. Clone behavior, then improve it through play

1. **Pilot on 20 POV-hours** from one well-represented map. Start with frozen visual features, BF16 computation and FP32 master weights. Reuse DDP and the existing optimizer as a control. Compare cached and online features before scaling. At 16 Hz, the [NF4 codec](../transformers/model5/storage.py) uses roughly 71 GB for this pilot at 300×384 patches. At 900 hours, feature payload alone grows to 3.17 TB, or 12.69 TB at the old resolution. The data volume showed about 6 TiB free during planning. Cache only the winning encoder and avoid duplicated windows.
2. **Control the experiments.** Compare a two-slot head without action history, then add delayed or partially masked executed controls, then a small two-layer autoregressive decoder predicting four or eight 32 Hz slots. Change one variable at a time. Execute just the first two slots initially and replan. Score how often the policy fails to change a held key. Use both teacher-forced and self-fed evaluation. The [E116 probe](../experiments_out/e116_synthprobe) makes longer chunks a hypothesis to test.
3. **Improve supervision.** Report per-head losses and gradient contributions. Compare the current keyboard-heavy loss with balanced event sampling and explicit transition metrics. Keep an unweighted held-out distribution. Add low-weight auxiliary supervision for visible state, motion and round phase where labels are reliable. Mask padding, death and round boundaries. Select checkpoints using closed-loop performance. Expand to 100 hours and then the available corpus only if this improves the baseline.
4. **Fine-tune with PPO.** Freeze a copy of the best BC policy. Start with frozen vision, train the temporal model and decoder, and use a separate [asymmetric critic](https://arxiv.org/abs/1710.06542). Begin with synchronous on-policy collection and short contiguous training sequences with context warm-up. Log sampled action probabilities, policy version, executed slots, delays, terminal metrics and reward components. Replay each rollout through the old policy and verify probability ratios near one before updating. Include only executed actions in the joint likelihood, excluding cancelled slots. Avoid smoothing or sampling changes that cannot be reproduced during training.
5. **Protect transfer.** Mix real demonstration batches into PPO updates and compare a KL penalty to the frozen BC model against a moving reference. Evaluate the supplied reward components separately, prioritize task completion and round outcomes, and watch for reward gains accompanied by worse real behavior. Randomize latency, frame drops, lighting and HUD only within measured ranges. Compare pre-RL and post-RL checkpoints in the private client at every major stage. If simulator gains fail to transfer, stop scaling PPO and investigate the observation gap or collect controlled recovery demonstrations.

## 5. Optimize the measured bottlenecks

- **Live control.** Remove per-slot Python sampling and synchronous [trace copies](../inference/model5_runtime/sampler.py#L187) from the hot path. Replace [KV concatenation](../transformers/model5/backbone.py#L87) and [whole-cache eviction](../transformers/model5/model.py#L184) with fixed-size cyclic storage, position counters and correct causal masking. Use monotonic deadlines for both actions. Track frame age, duplicates, missed slots and actual application times.
- **CUDA graphs.** Establish eager parity, then compare `torch.compile` and explicit [CUDA graph replay](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/) at fixed batch sizes. Warm up, reuse memory addresses, capture the policy first, and add simulator work only after checking stream capture support. Test random sampling, reset masks and cache wraparound against the reference. Keep logging, host I/O and variable-sized work outside capture.
- **Training.** Model5 already used compiled DDP and a fast loader. Benchmark useful frames/s and time to a fixed evaluation score. Check GPU traces for loader stalls, device synchronization, memory bandwidth and communication. Start with one GPU, then benchmark four independent experiments and four-rank DDP. Prefer per-rank local simulations and synchronous gradients until measurements justify a separate inference service.
- **Kernels.** Profile with Nsight Systems and Compute. Candidates include fused preprocessing, cache writes with RoPE, NF4 decode and batched action sampling. Keep a custom Triton or CUDA implementation only after numerical and gradient tests where applicable and a repeatable end-to-end gain. A proposed threshold is 5% speedup or a clear p99 deadline improvement.

## Decision criteria

| Test | Proposed acceptance criterion |
|---|---|
| Streaming correctness | Batched and streaming outputs agree within measured precision tolerances, including after resets, partial episodes and at least ten cache wraps. |
| Live performance | Initial target of ≤15 ms policy p99 at batch one and ≥99% on-time actions at 32 Hz. Separately report capture-to-application p99 and performance with five streams. |
| Learning | Beat no-op, action-frequency and previous-action baselines. Compare E122, Model6 BC and Model6 PPO with the same observation restrictions and delay. Track task completion, stuck time, recovery, action switching and round wins. |
| Transfer | Screen with 100 paired simulator episodes and 20 paired private-client trials per candidate. Confirm promising variants with three training seeds and more independent matches until a match-level confidence interval resolves a useful gain. Treat inconclusive results as inconclusive. |

**Start by reproducing E122 online, auditing timing and splits, validating the simulator build and one map, and recording end-to-end latency and throughput.** These results determine whether the next investment belongs in the data, the simulator, or Model6.
