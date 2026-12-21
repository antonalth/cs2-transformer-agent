"""Play the missing third arm of the fixed G200 deathmatch evaluation.

Run inside the model6 image with the checkpoint directory mounted read-only.
Each world has its own fixed, random cycle of teammates. Shuffle complete
plans at refresh, before Live66 applies the recipient's age and life mask.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from . import squad66
from .squad65_play import play
from .squad69 import LARGE, Model
from .squad69_eval import Camera
from .squad69_stream import (ASSET, Renderer, SEED, TEAM_BUILD, TeamHUD,
                             TeamWorlds, VISION, encoder, load_scenes)


def donor_table(order):
    """For any live mask, skip dead donors. A sole survivor keeps its plan."""
    table = np.tile(np.arange(5), (32, 1))
    for mask, row in enumerate(table):
        active = order[(mask >> order) & 1 == 1]
        row[active] = np.roll(active, -1)
        assert sorted(row) == list(range(5))
        if len(active) > 1:
            assert (row[active] != active).all()
    return table


class Shuffled(Model):
    def reset_test(self, seed, n):
        rng = np.random.default_rng(seed + 81000)
        self.cycles = np.stack([rng.permutation(5) for _ in range(n)])
        device = self.planner.freq.device
        self.table = torch.tensor(np.stack([donor_table(o) for o in self.cycles]), device=device)
        self.world = torch.arange(n, device=device)
        self.bits = 1 << torch.arange(5, device=device)
        self.original = self.sent = None
        self.audit = []

    def plan_group(self, raw, alive, reset, comm, cache=None, offset=0):
        z = super().plan_group(raw, alive, reset, comm, cache, offset)
        mask = (alive[..., 0] * self.bits).sum(-1)
        donor = self.table[self.world, mask]
        sent = z[self.world[:, None], donor]
        self.original = z.flatten(0, 2)
        self.sent = sent.flatten(0, 2)
        self.multi = (alive.sum(1) > 1).expand(-1, 5).reshape(-1)
        return sent

    def act(self, feats, z, age):
        action, value = super().act(feats, z, age)
        if self.original is not None:
            # Compare on exactly the current visual state. Never execute the
            # counterfactual action or feed it back into the fast or slow path.
            ready = age[:, 0] > 0
            own = self.original * ready[:, None]
            alt, _ = super().act(feats, own, age)
            def axes(p):
                return p[:, 0, 2:8].reshape(-1, 2, 3).argmax(-1)
            wrong = (z != self.sent * ready[:, None]).any(-1)
            delta = (z != own).any(-1)
            changed = (axes(action) != axes(alt)).any(-1)
            self.audit.append(torch.stack([ready, self.multi & ready, delta, changed, wrong], -1))
        return action, value


def select_device(min_free_mib):
    # This job only needs one card. Avoid initializing any other CUDA context.
    for i in range(600):
        data = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free',
                                        '--format=csv,noheader,nounits'])
        free = list(map(int, data.split()))
        if max(free) >= min_free_mib:
            dev = int(np.argmax(free))
            print('GPU', dev, 'free MiB', free)
            os.environ['CUDA_VISIBLE_DEVICES'] = str(dev)
            torch.cuda.set_device(0)
            torch.cuda.set_per_process_memory_fraction(
                2210 * 1024**2 / torch.cuda.get_device_properties(0).total_memory)
            return
        if i % 30 == 0:
            print('waiting for free memory', free)
        time.sleep(1)
    raise RuntimeError('no GPU with sufficient spare capacity')


@torch.no_grad()
def run(root, out, tag, blocks, min_free_mib):
    save = torch.load(root / f'{tag}.pt', weights_only=True, map_location='cpu', mmap=True)
    assert save['arm'] == LARGE
    if tag == 'bc010':
        assert (save['step'], save['seen']) == (4767, 30625046)
    with torch.device('meta'):
        net = Shuffled(LARGE)
    net.load_state_dict(save['net'], strict=True, assign=True)
    net.eval()
    select_device(min_free_mib)
    torch.manual_seed(SEED)
    squad66.MAX_GROUPS = 960 // squad66.STRIDE
    with torch.cuda.stream(torch.cuda.Stream()), Renderer(
            TEAM_BUILD / 'libeval.so', ASSET, 'de_dust2', 30, backend='optix') as renderer:
        # A concurrent trainer may be loading a new map when the initial check
        # runs. Recheck after the simulator has finished building its geometry.
        if torch.cuda.mem_get_info()[0] < 2850*1024**2:
            raise RuntimeError('insufficient room for the policy after scene loading')
        env = TeamWorlds(renderer, load_scenes(), 6, dm=True, seats=5, spacing=800,
                         reaction=12, inplace=True)
        hud = TeamHUD('cuda')
        eye = Camera(env, net.cuda(), encoder(VISION))
        for block in blocks:
            file = out / f'{tag}_shuffled_dm_{block}.npz'
            seed = 696000 + 10 * block
            if file.exists():
                raise FileExistsError(file)
            net.reset_test(seed, 6)
            trace, start, _, info = play(env, eye, hud, net, 'dm', seed)
            trace, start = trace.cpu().numpy(), start.cpu().numpy()
            np.testing.assert_array_equal(start, np.load(root / 'matches' / f'start_dm_{block}.npy'))
            with np.load(root / 'matches' / f'{tag}_dm_{block}.npz') as ref:
                # The first decision must be unchanged. No plan is ready yet.
                np.testing.assert_array_equal(trace[:, :, 0], ref['trace'][:, :, 0])
            audit = torch.stack(net.audit, 1).view(6, 5, 959, 5).cpu().numpy()
            assert not audit[..., 4].any()
            np.testing.assert_array_equal(audit[..., 1], audit[..., 2])
            assert not (audit[..., 3] & ~audit[..., 2]).any()
            print('ready, eligible, swapped, changed move, errors', audit.sum((0, 1, 2)))
            info.update(step=save['step'], seen=save['seen'], mode='shuffled')
            np.savez_compressed(file, trace=trace, start=start, audit=audit,
                                cycles=net.cycles, info=json.dumps(info))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--tag', default='bc010')
    parser.add_argument('--blocks', nargs='+', type=int, default=[0, 1, 2, 3])
    parser.add_argument('--min-free-mib', type=int, default=19000)
    args = parser.parse_args()
    run(args.root, args.out, args.tag, args.blocks, args.min_free_mib)
