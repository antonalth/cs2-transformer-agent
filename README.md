# CS2 Transformer Agent · Model 6

This branch contains the early [replay and policy experiments](transformers/model6/). See [main](https://github.com/antonalth/cs2-transformer-agent) for the team policy.

Clone the simulator alongside the training code and run the CPU checks from the repository root. Set `M6_IMAGE` to a local PyTorch image with `g++` and the [Python dependencies](transformers/model6/requirements-cpu.txt).

```bash
git clone https://github.com/antonalth/cs2model_cs2c_fork.git cs2.c
git -C cs2.c switch --detach 34045c6a4dc34ae479cfb9cdece7b332970d5fdb
bash transformers/model6/docker.sh sim
```

Keep game assets, datasets, model weights and credentials outside Git.
