"""Probe what the pinned deathmatch renderer and the native tick actually do."""
from pathlib import Path
import numpy as np
from PIL import Image
import torch

from model6.rl_dm_cache import environment
from model6.rl_dm_score import TEAM_BUILD, Renderer, ASSET

root = Path("/media")
with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
    with Renderer(TEAM_BUILD/"libeval.so", ASSET, "de_dust2", 4, backend="optix") as renderer:
        env = environment(renderer, 4, ffa=True, seats=12, solo=True, level="normal")
        print("Native viewmodel", renderer.viewmodel)
        ids, counts = np.unique(env.gear[..., 2].cpu().numpy(), return_counts=True)
        print("Spawn loadout counts", dict(zip(ids.tolist(), counts.tolist())))
        for item, name in [(6,"awp"), (16,"scout"), (1,"primary")]:
            env.gear[..., 2] = item
            env.start(249)
            prior = env.select(env.scan())[0, 0].cpu().numpy()
            action = env.idle.clone()
            action[:, 0, :2] = torch.tensor([3., 5.], device="cuda")
            env.play(action)
            after = env.select(env.scan())[0, 0].cpu().numpy()
            delta = (after[3:5] - prior[3:5] + 180) % 360 - 180
            print(name, "camera delta for +3 right / +5 up", delta)
            np.testing.assert_allclose(delta, [-3., -5.], atol=.01)
            for phase in ["base", "zoom", "release", "second"]:
                if phase != "base":
                    action.zero_()
                    if phase in ("zoom", "second"):
                        action[:, 0, 10] = 1
                    env.play(action)
                env.project()
                rgb = env.view()[0].cpu().numpy()
                print(name, phase, "corner luminance", round(rgb[25:60, :20].mean(), 1))
                if phase != "release":
                    Image.fromarray(rgb).save(root/f"sim-{name}-{phase}.png")
