# Model6 pilot | 14 December 2026

See the [250 ms planner and cs2.c results](../../docs/model6-plans.md) for the latest closed-loop tests. This is a single-player experimental path alongside Model5. The training input is RGB and optional past stereo sound. The replay reader reconstructs all ten players so each living participant can supply a separate point of view. The actor never receives the scene state or round outcome.

## What worked on CPU

| Check | Result |
|---|---|
| Raw demo ingestion | Seven training demos on Dust II, 142 rounds, 191,912 shared scenes, 1,360,566 eligible POV frames before windowing. The scene files total 156 MiB. |
| Usable sequences | 19,870 disjoint four-second windows within individual POVs, or 22.08 POV-hours. Different players can share the same moment. |
| Reconstruction | Across 5,591 sampled player states, positions matched the old SQLite data exactly. The 11 selected key bits matched in both slots and maximum mouse error was 0.000031 degrees. This checks consistency with the old extraction. Both methods estimate mouse inputs from the demo. |
| Simulator | 5,156 checks passed on synthetic geometry, including 5,120 repeated steps over five modes. This is the CPU subset in [sim_cpu.sh](sim_cpu.sh). Two CUDA simulation parity checks failed. See the [GPU results](../../docs/model6-benchmarks.md). |
| Model5 control | E122 steps 514000 and 517195 loaded strictly. Batched and streaming hidden states agreed within 0.000001 on two eight-frame dev clips using the local S+ encoder, NF4 and the win prefix. FP32 CPU replay does not test the live sampler. |
| Model6 | 21,596,544 frozen DINOv3-S parameters and 79,083,613 policy parameters. Full-size streaming vs batch max logit difference was 4.89e-7 across 64 frames in FP32. BF16 KV storage is 3 MiB per player. Tests with a smaller model cover ten wraps and an individual reset. PyTorch reported unavailable NNPACK CPU acceleration during the streaming check. |
| Learning check | Two eight-frame training clips with preceding audio, fixed seed 6, 16 AdamW updates. Sum of five losses fell from 9.7146 to 2.6850. This only tests whether gradients and labels can fit a tiny batch. No trained policy was retained. |

### Timing and splits

The original 206 training / 52 validation manifest groups files by demo. We grouped again by the most frequent complete ten-person Steam ID roster at round starts. We kept the original 52 for evaluation and quarantined 56 training demos with the same roster as a holdout. That left 131 training and 19 development demos. This conservative comparison can exclude distinct matches. It does not prevent individual player overlap or prove an older model has never seen the test set. Of 42,671 indexed POVs across all partitions, only the training partition is used for cloning. The index skipped 2,680 missing media pairs, 180 identity or recording issues and nine manually rejected POVs. No recordings were moved.

The [timing audit](alignment.py) sampled 128 four-second clips from 82 training demos across both sides, active play, transitions and pre-death intervals. For frame i we correlate screen translation from i−1 to i with summed deltas at ticks t+k and t+k+1, where t is the nominal frame tick. Over 16,102 usable pairs the horizontal correlation peaked at k = −3 (0.817 vs 0.616 at zero). 117 clips peaked at −3 or −4. The vertical correlation peaked at −3 too. We found 14 missing delta ticks and 209 opposing movement labels. The stereo tracks ran a median 25.8 ms longer than video. Duration alone cannot establish audio sync.

**Keep the timing offset experimental.** The measured peak describes motion already visible in the image. Moving the targets to that peak would train the model to reconstruct past motion. The recorded-video pilot keeps the old first-label index by default. Compare that with offsets −1 and +1 using real closed-loop evaluation. Each audio window ends at the nominal frame timestamp. Replays use exact snapshots at t and actions from (t,t+2] and (t+2,t+4]. Button labels are the union over each pair of ticks. Opposing directions are masked in the affected movement loss.

## Run locally

From the repository root, [docker.sh](docker.sh) uses the cached PyTorch image by ID, a private temporary filesystem, no network, limited CPU and a non-root user. Only the GPU commands below expose devices. The current host has an offline dependency directory at `tmp_model6/lib`. For another machine, install [requirements-cpu.txt](requirements-cpu.txt) in a compatible PyTorch image and set `M6_IMAGE` to its ID. Rebuilding the renderer needs the pinned [cs2.c fork](https://github.com/antonalth/cs2model_cs2c_fork/tree/2d70c285ffbf5b57d974fabb62d306af188348f1) source, its audit checksums and a local CUDA 12.9 toolkit. The current build targets SM 120. It expects [NVIDIA OptiX headers](https://github.com/NVIDIA/optix-dev/tree/fff65c2a7c592f1ea5f1661ad7d2381cf965f9bd) at `tmp_model6/optix-dev`. The build verifies the pinned hashes.

```bash
bash transformers/model6/docker.sh test
bash transformers/model6/docker.sh index
bash transformers/model6/docker.sh alignment
bash transformers/model6/docker.sh baseline
bash transformers/model6/docker.sh overfit
bash transformers/model6/docker.sh sim
bash transformers/model6/docker.sh build
bash transformers/model6/docker.sh replay
bash transformers/model6/docker.sh check
```

The existing seven-file inbox uses container paths under `/data/demos`. To process a different folder, set `M6_DEMOS` to its absolute host path. Files must be uncompressed `.dem` files at its top level. Processing is sequential. Set `M6_TIMEOUT` in seconds for larger folders. The importer hashes file contents and skips existing scene files matching the schema and parser version. Per-file failures are reported and make the process exit nonzero after the batch. The current parser uses [demoparser2](https://github.com/LaihoE/demoparser) 0.42.2. It handles preliminary rounds, repeated end events, and non-playing coaches. It requires ten stable active roster slots and five consecutive ticks, so it can exclude unusual rounds.

```bash
M6_DEMOS=/absolute/path/to/demos bash transformers/model6/docker.sh replay
bash transformers/model6/docker.sh verify 0cc409e7270af7ba885e0df52aa21ef3 /work/scenes/4b07791e9bd080681b8f5445c7a1426718ed753b02cff3a246c6aa2457bf3115-v4-0.42.2.npz
```

The `verify` command requires the matching legacy database. The `check` command exercises the seven-file training fixture and requires the compiled library. The pilot filters the cumulative scene directory by map and training roster, then shuffles files and windows. It reserves approximately 10% of previously unseen rosters for development using a stable hash. Keep the scene cache separate per experiment when comparing different corpora.

## GPU pipeline

The [December measurements](../../docs/model6-benchmarks.md) include a short four-GPU training run, held-out testing and the remaining simulator limitations. The [experiment plan](../../docs/model6-plan.md) covers the longer-term work. The initial pilot models a single POV, with a shared policy across players.

### Rebuild Dust II if needed

This host already has Steam app 730 in `/mnt/trainingdata/cs2-steam/install` and a compiled map under `/mnt/trainingdata/cs2-steam/bake`. The [build script](bake_dust2.sh) expects [Source 2 Viewer CLI 21.2 for Linux x64](https://github.com/ValveResourceFormat/ValveResourceFormat/releases/tag/21.2) unpacked under `tmp_model6/vrf`. The ZIP SHA-256 is `e097d2d69854fa28d2ae7bd3698de23fc922f64a89037abedb3ed8b34527f8ba`. It verifies executable and library hashes, compiles the map tool, exports local content, converts the lightmaps and checks geometry and navigation. Use a fresh output directory for each build. The sky texture name is specific to the tested Steam build. Keep game files local.

```bash
M6_STEAM=/mnt/trainingdata/cs2-steam/install M6_EXPORT="$PWD/tmp_model6/new-bake" bash transformers/model6/docker.sh bake
```

### Run bounded checks

Set `M6_GPU` to an idle GPU. The `ddp` command uses all four devices regardless of that variable. Check that they are free first. `M6_ASSETS` defaults to `tmp_model6/export`, which also contains an identical local build. Paths passed to Python use the container filesystem. The launcher maps `tmp_model6` to `/work`.

```bash
export M6_GPU=0 M6_ASSETS=/mnt/trainingdata/cs2-steam/bake
scene=4b07791e9bd080681b8f5445c7a1426718ed753b02cff3a246c6aa2457bf3115-v4-0.42.2.npz
bash transformers/model6/docker.sh render "$scene" --backend optix
bash transformers/model6/docker.sh bench-render "$scene" --backend optix --widths 320 --batches 64 128 256 512 --repeats 300
bash transformers/model6/docker.sh compare
bash transformers/model6/docker.sh benchmark --stage live --fast
bash transformers/model6/docker.sh benchmark --stage vision --fast
bash transformers/model6/docker.sh benchmark --stage train --fast
bash transformers/model6/docker.sh pilot --backend optix --batch 2 --frames 64 --steps 8
bash transformers/model6/docker.sh bc --batch 4 --steps 60 --stock --eager
bash transformers/model6/docker.sh bc --batch 4 --steps 60
bash transformers/model6/docker.sh ddp --batch 8 --steps 80
bash transformers/model6/docker.sh evaluate /work/dust2_pilot.pt --offset 0
```

- `render` repeats a fixed batch. `bench-render` shuffles demo states, checks determinism and player influence and compares with the native renderer. Choose `native`, `cuda` or `optix`. The library has process-global workspaces. Use one map and one CUDA stream per process. An optional trusted sibling `cs2_models.cs2mdl` enables the external model pack. This run used the built-in player shapes.
- `compare` needs the seven-file `conversions.jsonl` manifest and original recordings. It tests geometry and timing with paired views.
- `benchmark` uses GPU-resident inputs. Remove `--fast` for standard DINOv3. The [optimized encoder](vision.py) supports the pinned frozen ViT-S/16 and CUDA BF16. The [live graph](fast.py) uses a ring buffer and fixed input and output addresses. Fill the inputs on the capture stream, reset individual players as needed, and consume results before replaying.
- `pilot` is the small eager smoke test. [bc and ddp](train_replay.py) are accelerated replay training. Both count warmup as real updates. Each sequence has 64 observations at 16 Hz. Batch size is sequences per GPU. The original 600-step test used `ddp --batch 8 --steps 600 --save /work/dust2_pilot.pt`. Saving uses exclusive creation. Choose a new name to retain another policy. Only snapshot runs save optimizer state. All checkpoints require the external frozen encoder.
- [evaluate](evaluate.py) uses the training cache for the action-frequency baseline. It reads development demos into a separate cache, with the same labels for rendered and real video. Keep the training cache unchanged for comparable results. `--offset 1` is an alignment diagnostic only.

The actor sees RGB and optional past stereo sound. The replay path explicitly marks audio absent. It renders a 90° horizontal field of view at 320×240, approximate smoke events and basic player poses. It omits the live HUD, viewmodel, detailed animation, flash and dynamic object state. It skips scoped POVs and scenes with more than four clouds. The policy has three pooled vision tokens and one decision token per frame, full causal GQA, two 32 Hz control slots, conditional mouse bins, two movement groups and seven buttons. Purchase controls, team coordination, PPO and private-client validation remain future work.

Run outputs under `tmp_model6/` are ignored by Git. Look for `splits.json`, `recordings.jsonl`, `alignment.json`, `baseline.json`, `conversions.jsonl`, `verified.jsonl`, `integration.json` and `overfit.json`. The conversion and verification logs describe the seven-demo run. The `provenance/` directory holds a source snapshot, selected legacy changes, E122 settings and wheel hashes. `versions.txt` records the installed package versions.

## OpenCS2 ingestion

[OpenCS2 raw demos](https://huggingface.co/datasets/blanchon/opencs2_dataset_demo) are separate from the seven-demo pilot. The host launcher uses `/mnt/trainingdata/opencs2` by default. Revision `912a363098feec3f220e41d68634d2f71676c28b` lists 1,988 distinct demos. The host downloads four files at a time, prioritizing Dust II. A verified file is named `demos/<sha256>.dem` after its byte count and hash match the manifest. The offline Docker job runs three CPU workers, parsing only finished files. It validates each scene with the Model6 replay reader and counts disjoint 64-frame windows. No GPU or compiled map is required to extract scenes.

```bash
bash transformers/model6/opencs2.sh status
```

For a new run or recovery after interruption, launch from the repository root in separate host sessions. Start the download first and wait for `download.lock` before starting the extractor. Leave active sessions running. The extractor catches up and exits after the downloader releases its lock.

```bash
tmux new-session -d -s opencs2-download 'bash transformers/model6/opencs2.sh download'
tmux new-session -d -s opencs2-extract 'bash transformers/model6/opencs2.sh extract'
```

A rerun rechecks hashes, resumes partial downloads, reuses versioned scene files and rebuilds `conversions.jsonl`. Check the final summaries in `logs/download.log` and `logs/extract.log` for missing files and parse errors. The manifest preserves the original paths. The conversion index records original paths, source hashes, actual parsed maps, patches and window counts. **This is an unsplit archive.** Keep known holdouts separate before training. The optional `catalog.csv` in the current archive provides CounterStrike-10K split labels where an exact hash matched. Blank fields mean unknown. Use parsed map values over filename hints.

## Dust II snapshots and mixed cloning

The current [pinned selection](dust31.json) contains 31 OpenCS2 training demos and four validation demos. The host copy is in `tmp_model6/dust31`. The two scene folders and manifest are sufficient for training on renders. The additional `raw/train` and `raw/dev` links point at the verified host archive. They are for use on the host.

[subset](subset.py) requires the archive catalog and local `splits.json`. It filters by source split, whole series, scene map and known ten-player rosters, excluding multipart demos. Each snapshot stores hashes of both raw and converted files. The archive is growing. Rebuilding the selection rechecks the rosters against the downloaded Dust II holdouts and can reject a newly conflicting training match. Use a fresh directory for a new selection. Omit `--selection` to choose by count with `--train` and `--dev`. A saved snapshot stays fixed while new demos arrive.

[video-cache](prepare_video.py) also needs the local seven-demo pilot cache and recordings index. This run cached 876 training clips and 128 development clips, about 15 GB of RGB. It pairs recordings with the same demo targets used for direct rendering at the nominal timestamp. Both paths mark audio absent. Reuse the existing caches on this host. To build fresh copies and run a short comparison on a free GPU, use new paths as below.

```bash
bash transformers/model6/docker.sh subset /work/new_subset --selection /code/model6/dust31.json
bash transformers/model6/docker.sh video-cache /work/new_video
export M6_GPU=0
bash transformers/model6/docker.sh bc --batch 8 --steps 60 --snapshot /work/new_subset --video /work/new_video --real 1 --save /work/example.pt
bash transformers/model6/docker.sh score /work/new_subset /work/new_video /work/example.pt
```

- `--real` counts recorded sequences per GPU per update. At batch eight, use 0 for rendered only, 1 for 12.5% recordings, or 8 for recorded only. The rendered path loads compact scene arrays into RAM per process. Use small snapshots. Recorded frames use memory mapping.
- Replace `bc` with `ddp` for four GPUs. Ranks take contiguous portions of one shuffled sequence of window indices per source. Set `--resume /work/example.pt` with the same snapshot, configuration and world size and a fresh save path. Both warmup and timed steps are additional updates. The optimizer, policy and sample position are restored. Resume assumes unchanged cache files, frozen vision weights and map assets.
- Optional `--history` projects the previous frame's two control slots onto the decision token. `--history-dropout` defaults to 0.5. A live caller passes the applied slots to `Stream.feedback` after each observation. The first observation after reset ignores prior controls. Test with `benchmark --stage live --fast --history`.
- [score](score.py) accepts multiple checkpoints and uses the same held-out observations for all of them. History policies get separate self-fed and teacher-forced scores. Self-fed predictions influence the next control input only. Observations remain prerecorded. See the [benchmark report](../../docs/model6-benchmarks.md) for limitations.
- `--mouse-zero-weight` scales each mouse axis's zero bin in the normalized cross-entropy, default 1. The experimental value 0.05 greatly increased spurious motion. Evaluate signed motion, false motion and angular error together before changing the default.

To recheck the current snapshot against newly arrived holdouts and the stored file hashes, run the following. This is read-only and fails if the split no longer qualifies.

```bash
bash transformers/model6/docker.sh subset /work/dust31 --check
```

To score the two pinned policies on this host with a free GPU, use the existing paths.

```bash
M6_GPU=0 bash transformers/model6/docker.sh score /work/dust31 /work/paired_dust /work/dust_exp/{mixed31,weighted31}.pt
```

## Mouse models

[Experiments and results](../../docs/model6-mouse.md) cover three heads and an optional screen motion input. The original `flat` head remains the default. `--mouse-head gated` separates zero, sign and absolute magnitude. `--mouse-head joint` models 33×33 outcomes per slot. `--motion` adds causal screen displacement from consecutive 320×240 images. The checkpoint stores both options. Existing flat checkpoints still load.

Example commands for four free GPUs and the existing pinned dataset follow. Use a fresh checkpoint path for every training run.

```bash
bash transformers/model6/docker.sh ddp --batch 8 --steps 600 --snapshot /work/dust31 --video /work/paired_dust --real 1 --mouse-head gated --motion --save /work/new_gated.pt
M6_GPU=0 bash transformers/model6/docker.sh score /work/dust31 /work/paired_dust /work/dust_exp/mixed31.pt /work/new_gated.pt --mouse
M6_GPU=0 bash transformers/model6/docker.sh benchmark --stage live --fast --mouse-head gated --motion --decoder median
```

The `--mouse` evaluation compares mode, median and direction-first decoding. To run deterministic inference, use `Stream(policy, encoder, batch, sample=False, decoder="median")`. The output is the five action tensors. With no decoder, `sample=False` still returns logits. `sample=True` uses the full categorical distribution and returns sampled actions and their log probabilities. Choose the decoder before graph capture. Live motion state follows the same per-player reset flags as the KV cache. The training and scoring paths mark audio absent, so use `stream.present.zero_()` to match these conditions.

## 250 ms plans and native closed-loop evaluation

Use the [fork adapter](https://github.com/antonalth/cs2model_cs2c_fork/tree/2d70c285ffbf5b57d974fabb62d306af188348f1/src/model6) in a sibling checkout at the training repository root. For a fresh install, run the following before building the renderer. The build checks the original audited files and the three added CUDA files separately.

```bash
git clone --branch codex/model6-plans https://github.com/antonalth/cs2model_cs2c_fork.git cs2.c
git -C cs2.c switch --detach 2d70c285ffbf5b57d974fabb62d306af188348f1
bash transformers/model6/docker.sh build
bash transformers/model6/docker.sh build-loop
M6_GPU=0 bash transformers/model6/docker.sh loop-parity
```

With the Dust II snapshot, video cache, corresponding raw demos and compiled map available, recover per-tick controls. [ticks64](ticks64.py) verifies the source hash, tick grid, rounds, roster, eligibility and aggregated targets before publishing separate files. The archive job can keep running. Never concatenate adjacent scenes across player, round, death or clip boundaries. The [window code](plan.py) masks incomplete final plans inside each 64-image clip.

```bash
bash transformers/model6/docker.sh ticks64 /work/dust31 /work/paired_dust /work/ticks64
```

The example below uses fresh output names. Each four-GPU training command uses all devices, so run them sequentially. Start long training from host tmux. The first command trains the original two-slot baseline. The next two train the planner, with and without replacing input histories with idle controls on half of the training plans.

```bash
common=(--batch 8 --steps 600 --snapshot /work/dust31 --video /work/paired_dust --real 1 --motion)
bash transformers/model6/docker.sh ddp "${common[@]}" --save /work/new_base.pt
bash transformers/model6/docker.sh ddp "${common[@]}" --ticks64 /work/ticks64 --save /work/new_plan.pt
bash transformers/model6/docker.sh ddp "${common[@]}" --ticks64 /work/ticks64 --plan-mask 0.5 --save /work/new_masked.pt
M6_GPU=0 bash transformers/model6/docker.sh plan-score /work/dust31 /work/paired_dust /work/ticks64 /work/new_base.pt /work/new_plan.pt /work/new_masked.pt
```

[loop4](loop4.sh) runs one process per GPU with distinct seeds, matching the seeds across policies. Each run creates a new output directory with per-GPU JSON logs and per-episode numeric arrays. Modes 3, 0 and 2 mean free roam, duel and competitive 5v5 respectively. Only one player uses Model6 in each environment. Use the other modes and durations explicitly for other tests. Settings p0, p4 and p8 commit 0, 4 and 8 ticks. A fresh queue starts with idle commands. The sample, cool and median suffixes select sampling at temperatures 1 and 0.8 or deterministic mouse medians and most likely movement. Stride 2 interleaves two visual histories sharing a single action queue so each history retains its 16 Hz interval. The legacy baseline supports stride 4.

```bash
bash transformers/model6/docker.sh loop4 /work/new_base.pt /work/new_plan.pt /work/new_rollouts --modes 3 0 2 --settings base-median base-sample p8-sample p4-sample p0-sample p8-median p0-median
bash transformers/model6/docker.sh loop4 /work/new_base.pt /work/new_masked.pt /work/new_fast --stride 2 --batch 32 --settings p8-cool --modes 3 2 0
```

[plan-score](plan_score.py) uses the policy's own predicted controls with fixed demo observations. [loop.py](loop.py) renders the actual resulting game state. Episode counters stop at termination. Terminal lanes stay in the batch until reset, so use active ticks for throughput when some episodes finish early. Live timing columns in the logs are rendering including input copy, encoder and policy, simulation, and total GPU time. The 16 columns of the saved episode arrays are ticks, horizontal path length, absolute camera movement, stationary ticks, return, done, win, loss, final X, final Y, yaw, pitch, starting X, starting Y, commanded movement ticks and ticks near the pitch limit.

## Perception, local motion and structured teachers

See the [perception experiments](../../docs/model6-perception.md) for scores and controls. These commands use the same snapshot and native labels as the 250 ms plans above. Use fresh output paths, and run training from host tmux. Each teacher uses a single device. Each student uses all four devices. The teachers see structured demo state only during offline training and scoring. No teacher weights or demo states are required by the distilled policy in the simulator.

```bash
run=transformers/model6/docker.sh
data=(/work/dust31 /work/paired_dust /work/ticks64)
for mode in motion ego scene; do
    M6_GPU=0 bash "$run" teacher "${data[@]}" "/work/$mode.pt" --mode "$mode"
done

plan=(--batch 8 --steps 600 --snapshot /work/dust31 --video /work/paired_dust --real 1
      --ticks64 /work/ticks64 --motion --plan-mask 0.5 --regions)
bash "$run" ddp "${plan[@]}" --save /work/regions.pt
bash "$run" ddp "${plan[@]}" --teacher /work/motion.pt --save /work/distilled.pt
bash "$run" ddp "${plan[@]}" --grid --save /work/grid.pt
```

The perception probe inserts one small brightness change per frame on the GPU and scores which of 12 tiles contains it. Only the paired diagnostic uses a clean reference. The recovery probe fits a causal regressor on the training recordings and runs the frozen motion teacher on its predicted features. Use unique checkpoint basenames. The input order for the localization probe is the original masked planner followed by the regional planner.

```bash
for seed in 13 42; do
    M6_GPU=0 bash "$run" perception /work/paired_dust /work/new_masked.pt /work/regions.pt --seed "$seed"
done
models=(/work/new_masked.pt /work/regions.pt /work/distilled.pt /work/grid.pt)
M6_GPU=0 bash "$run" recovery /work/paired_dust /work/ticks64 /work/motion.pt "${models[@]}" --save /work/recovered
M6_GPU=0 bash "$run" plan-score "${data[@]}" "${models[@]}" --diagnose --teachers /work/motion.pt /work/ego.pt /work/scene.pt
for model in regions distilled grid; do
    bash "$run" loop4 /work/new_base.pt "/work/$model.pt" "/work/loop-$model" --seed 8440 --batch 128 --settings p8-cool --modes 0 3
done
```

The diagnostic loss uses the same weighted sum as behavioral cloning. With `idle=true` every preceding control embedding is replaced by idle. The input for a later head within one tick still includes earlier recorded components for that tick. Only the rollout metrics feed back all the model's own predictions. The separate visual and motion permutations rely on the current additive fusion at the end of the trunk.

For the second set of duel starts, use the same models with a fresh seed and a unique directory for each run.

```bash
for model in new_masked regions distilled grid; do
    bash "$run" loop4 /work/new_base.pt "/work/$model.pt" "/work/hold-$model" --seed 18740 --batch 256 --settings p8-cool --modes 0
done
```

## Structured closed-loop teacher

[Experiment report and limitations](../../docs/model6-teacher.md) · [Measurements](../../docs/model6-teacher-results.jsonl). Rebuild `build-loop` after updating the fork to the revision pinned above. No rendered images are needed. The map loader and native simulator still use the existing shared libraries. These commands use the same local dataset and cached image as the perception experiments. Use fresh output filenames in a host tmux session. Each single-GPU action selects one device. Use a separate log per process.

```bash
run=transformers/model6/docker.sh
data=(/work/dust31 /work/paired_dust /work/ticks64)
M6_GPU=0 bash "$run" teacher "${data[@]}" /work/scene6.pt --mode scene --steps 3400 --milestones 612 1700
M6_GPU=0 bash "$run" teacher "${data[@]}" /work/repeat6.pt --mode scene --steps 3400 --limit 17136
M6_GPU=0 bash "$run" teacher "${data[@]}" /work/direct6.pt --mode scene --steps 3400 --chunk
M6_GPU=0 bash "$run" teacher-score "${data[@]}" /work/scene6.pt /work/repeat6.pt /work/direct6.pt --prefix-test
```

Generate training traces with the built-in controller in the controlled slot. Use the same input order for adaptation. The duel teacher used default explicit resets during collection, and the skirmish traces varied the profile. A comparison used varied duel profiles with seed base 501000. Each output file contains 6,144 episodes of at most 96 ticks. Terminal padding is masked. All action labels are separate from the state input.

```bash
for rank in 0 1 2 3; do
    M6_GPU=$rank bash "$run" teacher-loop --batch 1024 --batches 6 --frames 24 \
        --seed "$((401000+100*rank))" --collect "/work/native$rank.pt" &
done
wait
for rank in 0 1 2 3; do
    M6_GPU=$rank bash "$run" teacher-loop --batch 1024 --batches 6 --frames 24 \
        --mode 1 --vary --seed "$((601000+100*rank))" --collect "/work/pairs$rank.pt" &
done
wait
traces=(/work/native{0..3}.pt /work/pairs{0..3}.pt)
M6_GPU=0 bash "$run" teacher-adapt /work/blend6.pt "${traces[@]}" --chunk --players \
    --init /work/scene6.pt --steps 4800 --seed 6 --demos "${data[@]}"
M6_GPU=0 bash "$run" teacher-score "${data[@]}" /work/blend6.pt
```

For the second initialization, repeat both training commands with `--seed 36` and use the corresponding scene checkpoint. For the duel-only specialist, use only the native traces, omit `--players` and `--demos`, and use 1,200 updates. For the autoregressive control, also omit `--chunk`. Direct heads have four continuous mouse outputs per axis, two categorical movement axes per tick and seven binary outputs per tick. The planner-specific `--settings` are ignored for direct checkpoints. The original pixel distillation code requires a planner with compatible logits.

```bash
for rank in 0 1 2 3; do
    M6_GPU=$rank bash "$run" teacher-loop /work/blend6.pt --batch 1024 --mode 0 --frames 480 \
        --seed "$((843000+rank))" --vary --output /work/duels --reference 0 7 &
done
wait
```

Use `--mode 1 --frames 960 --batch 512` and seed base 843200 for skirmishes, or `--mode 2 --frames 160 --batch 32` and 843400 for 5v5 openings. Use unique output paths. Mode 2 runs only the first ten seconds. `--reference 0` is the learned model alone. Diagnostic substitutions use 1 for camera, 2 for movement, 4 for buttons and 7 for the full native bot. The saved episode arrays follow the schema in the original loop section. Summaries give wins and episode counts per GPU, so sum both across ranks before dividing.
