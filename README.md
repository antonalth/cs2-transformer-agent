# CS2 Transformer Agent

One policy controls five Counter-Strike 2 players using first-person video and stereo audio.

<p align="center">
  <img src="docs/images/model6-deathmatch.gif" width="720" alt="Model 6 on Dust II. Four highlights from a private CS2 deathmatch, including two scoped AWP kills, an AK-47 triple, a Glock-18 triple and a Scout double.">
  <br>
  <sub><strong>Model 6 highlights</strong> · Private 24-player CS2 deathmatch · 51 kills and 23 deaths in 10 minutes</sub>
</p>

[Policy](transformers/model6/team_study_net.py) · [Training](transformers/model6/pro_train.sh) · [Evaluation](transformers/model6/pro_monitor.py) · [Simulator](https://github.com/antonalth/cs2model_cs2c_fork)

## Model 7

The [team planner](transformers/model6/squad66.py) combines five player views twice a second. Each [executor](transformers/model6/quick_play.py) makes 16 decisions per second, with four ticks of mouse and keyboard control per decision.

![Model 7 architecture showing separate player histories, the joint team planner and direct visual and audio attention](docs/images/model7-policy.svg)

Each [player transformer](transformers/model6/quick_sensory.py) keeps 16 frames per layer. Its two layers can carry information across 31 frames. Every eighth frame, each player sends one summary to the planner. A dead seat contributes a status token.

The planner predicts two seconds of guidance per player. Each executor uses the first eight steps before the next refresh. It also reads the current visual and stereo features directly. The optional [combat head](transformers/model6/pro_sft_fit.py) handles aim and primary fire when the policy detects an enemy.

## Training

![Training from human demos through solo and team reinforcement learning, combat supervision and mixed play](docs/images/model7-training.svg)

| Stage | Code |
| --- | --- |
| Reconstruct synchronized human views on seven maps | [Replay](transformers/model6/scoped_replay.py) · [Stereo](transformers/model6/audio_mixer.py) · [Loader](transformers/model6/squad69_stream.py) |
| Learn human actions, future movement and visible-player detection | [Losses](transformers/model6/pro_supervision.py) · [Optimizer](transformers/model6/squad69_optim.py) · [Four-GPU launcher](transformers/model6/pro_train.sh) |
| Train in free-for-all and team deathmatch, then mix in 5v5 | [PPO](transformers/model6/pro_ppo.py) · [Sampling](transformers/model6/pro_sampling.py) · [Launcher](transformers/model6/pro_ppo.sh) |
| Compare checkpoints on fixed Dust II starts | [Benchmarks](transformers/model6/pro_monitor.py) · [Recording](transformers/model6/pro_record.py) · [Five-view replay](transformers/model6/pro_video.py) |

The supervised pass uses human action and plan targets. Additional simulator scenes teach perception. The optional combat stage fits a separate head on bot encounters after 30M PPO decisions. Its continuation requires the matching parent checkpoint and fitted head.

## Run the CPU checks

Use Docker with a local image containing Python 3.13, PyTorch 2.11, `g++` and the [pinned dependencies](transformers/model6/requirements-cpu.txt). The checks run offline on synthetic geometry without a GPU, game assets or model weights.

```bash
git clone https://github.com/antonalth/cs2model_cs2c_fork.git cs2.c
git -C cs2.c switch --detach 41b48fd51fc317083610b10f23f104c9277e3894
M6_IMAGE=your-local-image bash transformers/model6/docker.sh model7-test
```

The [GPU build](transformers/model6/build_scoped.sh) targets SM 120 with CUDA 12.9 and OptiX 9. Training also requires local maps, models, a [sound bank](tools/model7_audio_bank.sh), DINOv3 ViT-S/16 weights and the OpenCS2 archive. The launchers use `M6_SEVEN` for the seven-map data and `OPENCS2_ROOT` for the demo archive. Keep these inputs and all credentials outside Git. Use the [client harness](inference2/arena/) only on a private server you control.

[Contributors](CONTRIBUTORS.md) · [License](LICENSE) · [Notice](NOTICE)
