# Model6 on four RTX 5090s | 14 December 2026

**Direct demo rendering is fast enough for online behavioral cloning.** The four-GPU job processed 18,926 POV frames/s from cached scenes through optimizer updates. The pilot has a substantial movement-accuracy gap on recorded video. The [Dust II comparison](#dust-ii-comparison) below measures transfer, action history and mouse predictions.

[Reproduction commands](../transformers/model6/README.md) · [Experiment plan](model6-plan.md) · [Measurement records](model6-measurements.jsonl)

## What was measured

- Hardware was four RTX 5090 GPUs, SM 120, driver 580.196.07. Tests used offline Docker, PyTorch 2.11.0+cu128, Transformers 4.57.3, a CUDA 12.9 renderer build, OptiX 9 and pinned cs2.c revision `f871e709705d9fcb00e20cd5d5b0d9c443504396`.
- SteamCMD installed app 730, build 27215354, patch 1.42.0.1, under `/mnt/trainingdata/cs2-steam/install`. The two independent Dust II bakes matched SHA-256 `a25afb3182d23bf4529074baa5e198cd5e48c630e0b2d237de40351d10783d75`. All 243 base textures loaded, with 4,537,584 visual triangles and 2,242 nav areas. The compiler used its built-in site bounds. It passed lightmap orientation and all 510 tested nav paths.
- Seven earlier Dust II tournament demos on patches 14101–14103 supplied 19,870 non-overlapping 64-frame POV windows. At 16 Hz this is 22.08 POV-hours, including different players at the same instant. Scene files occupy 156 MiB. Parsing is a separate one-time cost. The two development demos took 6.65 and 7.09 seconds to convert on first use and under a second each to reopen with source hashing.
- A frame is one player observation. Each training frame predicts two 32 Hz control slots. The 100,680,157-parameter model uses a frozen DINOv3 ViT-S/16 and a 79,083,613-parameter policy. Tests used BF16 autocast with FP32 master parameters and fused AdamW. Playback omits audio and sets the missing-audio flag. The live benchmark supplies audio.

## Rendering

[Changing-state test](../transformers/model6/bench_render.py) on one GPU per backend. Each cell shows POV frames/s over 30 batches of 128, following five warmups. The timer includes state unpack, rendering and producing CUDA RGB. It excludes parsing, map initialization, disk I/O, host transfer and the model. Successive frames were shuffled, drawn from one demo.

| Resolution | Native | Wavefront CUDA | OptiX |
|---|---:|---:|---:|
| 160×120 | 25,104 | 44,489 | 100,337 |
| 320×240 | 8,081 | 17,861 | 41,817 |
| 640×480 | 2,294 | 5,801 | 13,697 |

Over 300 batches at 320×240, OptiX delivered 36,586, 42,319, 46,204 and **48,365 FPS** at batches 64, 128, 256 and 512 respectively. Batch 512 p99 was 10.78 ms per batch. For cloning, vision was fastest at 64 frames per encoder call, so the pipeline renders in groups of 64.

All three produced deterministic nonblank outputs. Removing the other players affected 47 of 128 sampled frames for each. Against native rendering, wavefront CUDA scored 42.95 dB PSNR and OptiX scored 41.86 dB. These are aggregate pixel comparisons between backends. They cannot establish accuracy against the actual game.

**Alignment check.** In [140 training views](../transformers/model6/compare_views.py), mean central edge correlation was 0.399 at the nominal tick, 0.556 one recorded frame later and approximately zero with shuffled pairings. At that best offset, spatial DINO patch cosine similarity averaged 0.830 versus 0.551 shuffled. The correct recording ranked first for 135/140 views. This is a timing diagnostic on the same samples used to choose the offset. The current map is newer than the demos. Simplified player shapes, missing HUD and viewmodel, approximate smoke and absent dynamic effects limit visual fidelity. The renderer never advances simulated physics.

## Behavioral cloning

[Training](../transformers/model6/train_replay.py) includes scene selection, packing, transfers, online rendering, frozen vision, policy, five losses, backward, clipping, synchronization across ranks when enabled and AdamW. The renderer runs outside graph capture. The encoder and training update use separate CUDA graphs. Synchronized wall time excludes setup, 12 actual warmup updates and saving. First sweep, 256 frames per update on each of four independent GPUs, 60 timed steps each.

| Renderer and model path | Frames/s |
|---|---:|
| Native, optimized | 3,254 |
| Wavefront CUDA, optimized | 4,156 |
| OptiX, standard encoder and eager execution | 3,401 |
| OptiX, optimized | 4,722 |

With OptiX, the optimized path improved throughput by 39% at matched batch size. A second 80-step sweep reached 4,719, 4,945, 5,104 and 5,278 FPS on one GPU with 4, 8, 16 and 32 sequences per update. Four-rank DDP at 8 sequences per rank reached 18,852 FPS, **3.57×** the single-GPU run with the same global batch of 2,048 frames. Final weights matched exactly across ranks.

The saved pilot at `tmp_model6/dust2_pilot.pt` used 612 updates in total, or 1,253,376 frames. Its 600 timed updates took 64.93 s. The first and last timed batch losses were 6.50 and 5.51 on different windows. This checkpoint is an experimental policy with no optimizer state. The independent small overfit checks reduced loss from 9.71 to 2.79 on real recordings over 16 updates and 9.78 to 5.23 on rendered frames over eight updates.

## Held-out transfer

[Evaluation](../transformers/model6/evaluate.py) used 64 four-second windows from each of two development matches, selected from different POV recordings. Both observation paths used the same two-slot demo targets and no audio. The losses below sum four categorical cross-entropies and a mean button BCE. Vertical mouse prediction is conditioned on the true horizontal bin. The frequency control uses smoothed independent training marginals, so movement accuracy offers the cleaner comparison.

| Input or control | Sum of losses ↓ | Joint movement accuracy ↑ |
|---|---:|---:|
| Training action frequencies | 6.388 | 16.35% |
| Pilot on rendered observations | 5.442 | 41.75% |
| Pilot on recorded video, nominal timestamp | 5.788 | 28.76% |
| Always stationary | — | 16.35% |
| Repeat previous human movement | — | 82.76% |

Shifting recorded frames one frame later gave 29.16% movement accuracy and 5.764 loss. That small gain leaves most of the gap and may expose motion from the label interval, so the nominal timestamp remains the main comparison.

Movement requires both axes correct, excluding opposing directions and the first frame of each clip, leaving 15,903 valid slots. The repeat control uses the previous observation's last human action for both slots. The pilot has no access to human inputs at inference. The persistence result highlights why a high aggregate accuracy can hide failure to change keys. Two matches cannot establish generalization, and offline prediction cannot establish playing strength.

## Component measurements

| Synchronized request p99 | One POV | Five POVs batched |
|---|---:|---:|
| Standard eager | 13.15 ms | 10.90 ms |
| Standard with CUDA graph | 3.12 ms | 4.10 ms |
| Optimized encoder and graph | **2.64 ms** | **3.56 ms** |

Each row used 250 sequential requests, starting with resident RGB and audio and ending with sampled actions on GPU. These are five independent policy states. Capture, networking, dispatch and game latency are excluded. [Cache parity](../transformers/model6/benchmark.py) matched eager logits exactly across 72 changing inputs including a partial reset and wrap. Sampling changed across graph replays. The six CPU tests and seven-demo integration passed.

The [optimized frozen encoder](../transformers/model6/vision.py) packs QKV weights, caches rotary tables and rotates Q and K with Triton. At 320×240 batch 64, a paired test improved from 5,284 to 7,706 FPS. Exact output checks passed across three resolutions and five batch sizes in the wider sweep. With precomputed resident patches, graph training reached 19,357 FPS on one GPU at batch 512. Feeding all 512 RGB frames through one encoder call reached 4,463 FPS. The integrated path improves on that by encoding in groups of 64. These are separate workloads. Reported PyTorch allocator peaks in raw logs exclude external allocations and cannot estimate total VRAM.

## Simulator status

Upstream synthetic GPU renderer tests passed. The unmodified simulation suite passed 124 of 126 checks. Resets and continuous actions at one tick per step matched. Discrete actions at four ticks per step diverged in 3 of 16,000 environment steps with navigation and 6 of 16,000 without it. Rewards differed 3 and 5 times respectively. All done flags agreed. Diagnostic builds changed the mismatch count without eliminating it. The upstream checkout and checks remain unchanged. Physics-only synthetic rates of 9.46–19.43 million single-tick environment steps/s exclude rendering, model inference and learning.

## Dust II comparison

All policies used the frozen DINOv3-S/16 encoder and a 12-layer, 768-wide causal transformer with 12 query and four KV heads. A decision token and three visual tokens represent each 16 Hz observation. The base model has 100.68M parameters including the encoder. The history variant adds 124,416 trainable parameters. Its bias-free projection embeds the preceding observation's two action slots in the decision token. The training mask hides the whole preceding pair on 50% of observations. Fresh and reset observations always see zeros.

The initial snapshot had 97,760 non-overlapping four-second windows from 32 OpenCS2 training demos. The four validation matches contained 6,705 windows. We scored 32 randomly selected windows per validation match and the same 128 paired local clips as the earlier pilot. All runs used seed 6, no audio, AdamW at 0.0001, and 612 optimizer steps including 12 warmup updates. All scores use greedy decoding, with the predicted horizontal bin conditioning the vertical bin. Validation game states are fixed. A prediction never changes the next image.

### Action history

The short runs each saw 313,344 POV frames at 4,895–4,983 frames/s on one GPU. The table shows both axes correct on local recorded video. A change means the human movement differs from the last slot of the previous observation. We exclude ambiguous previous controls from change and hold metrics.

| Training mix | Prior controls for evaluation | Movement | On changes |
|---|---|---:|---:|
| Rendered | None | 32.03% | 20.85% |
| Rendered | Human | 82.25% | 2.04% |
| Rendered | Self-fed | 24.66% | 16.65% |
| 7 rendered + 1 recorded | None | 26.83% | 20.30% |
| 7 rendered + 1 recorded | Human | 81.58% | 3.06% |
| 7 rendered + 1 recorded | Self-fed | 24.07% | 15.79% |

History made it easy to repeat the previous human input. Leave it disabled by default. The stream still supports feeding back executed inputs. Eager and captured logits matched exactly over 72 changing inputs with a partial reset and cache wrap. Including sampled feedback, synchronized graph p99 was 2.66 ms for one POV and 3.54 ms for five. We also verified single-GPU resumption of the mixed history checkpoint from step 612 through step 621.

### Four-GPU comparison

Each run processed 1,253,376 POV frames, 32 clips per update. Throughput includes data loading from the local caches, online rendering when applicable, visual encoding, gradient synchronization and optimizer updates. All four ranks ended with identical weights. Recorded data consists of only 876 cached windows from seven local training demos, so the recorded-only run reused each clip about 22 times. The runs match frame count and updates but differ in unique examples.

| Training data | FPS | OpenCS2 rendered | Local rendered | Local recorded | Recorded changes | Button micro-F1 on video |
|---|---:|---:|---:|---:|---:|---:|
| Earlier local pilot | 18,926 | 39.72% | 41.75% | 28.76% | 20.45% | 0.054 |
| OpenCS2 rendered | 18,944 | 40.50% | 41.99% | 37.24% | 21.51% | 0.246 |
| 7 rendered + 1 recorded | 19,055 | 40.01% | 41.75% | 39.11% | 21.59% | 0.216 |
| Local recorded | 19,969 | 27.52% | 31.88% | 36.27% | 22.18% | 0.394 |

The mixed policy had the highest recorded movement accuracy in this comparison. Its average contiguous movement duration was 254 ms against 247 ms for humans, including stationary periods and breaking at clip edges and invalid slots. The gain over rendered-only was concentrated on held inputs. Recorded-only scored highest on changes and the seven-button micro-F1. Two local validation matches and one seed are insufficient to establish the best mixture.

### Pinned snapshot and mouse ablation

One later arrival in the broader holdout pool shared its roster with training series 2392660. This holdout was outside the six evaluated matches. We removed that series for the [pinned set](../transformers/model6/dust31.json), retaining the same evaluation matches. This leaves 94,768 windows or 105.30 POV-hours of OpenCS2 training data. The two fresh checkpoints below both use seven rendered sequences and one recorded sequence per GPU, with history off. Each saw the same 17,136 rendered and 2,448 recorded windows in the same order.

| Checkpoint | FPS | Recorded movement | On changes | Correct mouse sign on moving axes | False motion on stationary axes | Mouse MAE |
|---|---:|---:|---:|---:|---:|---:|
| `mixed31.pt` | 19,094 | 38.63% | 21.90% | 0.38% | 0.03% | 0.634° |
| `weighted31.pt` | 19,051 | 38.79% | 22.34% | 58.78% | 93.44% | 0.842° |

Mouse metrics use the decoded 33-bin centers per axis per slot. The zero predictor gives 0.628° MAE. With standard cross-entropy, greedy decoding emits motion on only 0.31% of axes. Weighting the central bin at 0.05 raises this to 95.98% and increases error. Keep `mixed31.pt` as a movement baseline. Neither checkpoint provides usable mouse control. Test a separate calibrated motion probability and conditional direction/magnitude output before scaling up. Compare with a zero predictor, report false motion and evaluate rollouts. The simulator still needs the multi-tick check resolved before PPO.

[Machine-readable results](model6-dust-results.jsonl) include the 12 policy and feedback combinations on each of three inputs. All final scores use batches of 32 clips. Changing the BF16 batch shape from 128 to 32 shifted the mixed self-fed history result by 0.11 percentage points. The pinned checkpoint paths on this host are under `tmp_model6/dust_exp/`. All twelve Model6 unit tests passed.

The final read-only subset check passed after all 52 catalogued Dust II validation demos and 52 test demos arrived. The check matched both the archive and local scene hashes for all 35 selected demos. This does not exclude individual player overlap across different rosters.
