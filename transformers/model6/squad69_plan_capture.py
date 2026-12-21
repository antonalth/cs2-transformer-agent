"""Reproduce a saved G200 TDM benchmark, recording plans at issue time."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from . import squad66
from .squad65_play import play
from .squad69_eval import Camera
from .squad69_planner_probe import model
from .squad69_shuffle import select_device
from .squad69_stream import (ASSET, Renderer, SEED, TEAM_BUILD, TeamHUD,
                             TeamWorlds, VISION, encoder, load_scenes)


class Capture(squad66.Live66):
    """Keep the original sampling path and copy its inputs for CPU interventions."""
    def __init__(self, net, worlds, comm):
        super().__init__(net, worlds, comm)
        net.observations = []
        net.plans = []

    def __call__(self, features, alive, fresh):
        out = super().__call__(features, alive, fresh)
        self.net.observations.append(features)
        if (self.t - 1) % squad66.STRIDE == 0:
            self.net.plans.append(self.z)
        return out


@torch.no_grad()
def run(root, out, tag, blocks, min_free_mib, paired_tag=None):
    out.mkdir(exist_ok=True, parents=True)
    net, step = model(root / f'{tag}.pt')
    net.stream = Capture
    squad66.MAX_GROUPS = 960 // squad66.STRIDE
    if torch.cuda.device_count() == 1:
        torch.cuda.set_device(0)
        torch.cuda.set_per_process_memory_fraction(2210 * 1024**2 / torch.cuda.get_device_properties(0).total_memory)
        print('Waiting for renderer headroom on the selected GPU')
        deadline = time.monotonic() + 420
        while torch.cuda.mem_get_info()[0] < min_free_mib * 1024**2:
            if time.monotonic() >= deadline:
                raise TimeoutError('no renderer headroom')
            time.sleep(.05)
    else:
        select_device(min_free_mib)
    torch.manual_seed(SEED)
    print('Before loading renderer, free MiB', torch.cuda.mem_get_info()[0] // 2**20)
    with torch.cuda.stream(torch.cuda.Stream()), Renderer(
            TEAM_BUILD / 'libeval.so', ASSET, 'de_dust2', 30, backend='optix') as renderer:
        if torch.cuda.mem_get_info()[0] < 2850*1024**2:
            raise RuntimeError('insufficient room for the policy after scene loading')
        env = TeamWorlds(renderer, load_scenes(), 6, dm=True, seats=5, spacing=800,
                         reaction=12, inplace=True)
        hud = TeamHUD('cuda')
        eye = Camera(env, net.cuda(), encoder(VISION))
        print('Camera ready, free MiB', torch.cuda.mem_get_info()[0] // 2**20)
        jobs = [(tag, block) for block in blocks]
        if paired_tag:
            jobs.extend((paired_tag, block) for block in blocks)
        for label, block in jobs:
            if label != tag:
                # Keep the camera graph's parameter addresses. begin() resets the caches.
                other, step = model(root / f'{label}.pt')
                net.load_state_dict(other.state_dict())
                del other
                tag = label
            target = out / f'{tag}_plans_{block}.npz'
            features = out / f'{tag}_features_{block}.pt'
            if target.exists() or features.exists():
                raise FileExistsError(f'check existing results for {tag} block {block}')
            seed = 696000 + 10 * block
            trace, start, _, _ = play(env, eye, hud, net, 'dm', seed)
            trace, start = trace.cpu().numpy(), start.cpu().numpy()
            np.testing.assert_array_equal(start, np.load(root / 'matches' / f'start_dm_{block}.npy'))
            with np.load(root / 'matches' / f'{tag}_dm_{block}.npz') as saved:
                np.testing.assert_array_equal(start, saved['start'])
                np.testing.assert_array_equal(trace, saved['trace'])
            plan = torch.stack(net.plans, 1).view(6, 5, 120, net.plan_width).cpu().numpy()
            assert np.isfinite(plan).all() and len(net.observations) == 960
            torch.save(torch.stack(net.observations, 1).cpu(), features)
            np.savez_compressed(target, plan=plan, trace=trace, step=step, seed=seed,
                                exact_records=trace[..., 0].size)
            print(tag, block, 'exact trace', trace.shape, 'free MiB',
                  torch.cuda.mem_get_info()[0] // 2**20, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('tag')
    parser.add_argument('blocks', nargs='+', type=int, choices=range(4))
    parser.add_argument('--paired-tag', help='also capture these starts for a second checkpoint')
    parser.add_argument('--min-free-mib', type=int, default=11200)
    run(**vars(parser.parse_args()))
