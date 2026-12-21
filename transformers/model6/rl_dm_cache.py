"""Re-render simulator demonstrations through the pretrained visual encoder once."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from .dm_curriculum import DEFAULT_SEATS, LEVELS
from .motion import Motion
from .rl_dm_eval import MIB, check_free
from .rl_dm_examples import samples, annotations
from .rl_pilot import Renderer, ASSET
from .rl_suite import digest
from .round_env import load_scenes
from .round_policy import checkpoint_path
from .team_env import TEAM_BUILD, TeamWorlds, contacts
from .team_policy import Network


def limit(mib):
    torch.cuda.set_per_process_memory_fraction(mib*MIB/torch.cuda.get_device_properties(0).total_memory)
    check_free('startup', 7400)


def environment(renderer, worlds, ffa=False, seats=DEFAULT_SEATS, solo=False, level='medium'):
    spacing, reaction = LEVELS[('easy', 'medium', 'normal').index(level)]
    return TeamWorlds(renderer, load_scenes(), worlds, dm=True, seats=seats,
                      inplace=True, spacing=spacing, reaction=reaction, ffa=ffa, solo=solo)


@torch.no_grad()
def collect(net, env, frames, seed, perturb):
    snapshots, actions, records = samples(env.count, frames, seed, perturb, env.ffa)
    assert snapshots.shape[1:] == tuple(env.worlds.shape)
    states = torch.from_numpy(snapshots).cuda()
    if net is not None:
        flow = Motion('cuda', env.n, grid=True)
        patches = torch.empty(frames, env.n, 300, 384, dtype=torch.bfloat16)
        motion = torch.empty(frames, env.n, net.net.c.motion_dim)
        inputs = dict(patches=patches, flow=motion)
    else:
        inputs = dict(rgb=torch.empty((frames, *env.rgb.shape), dtype=torch.uint8))
    reset = torch.tensor(records[:, :, 4], dtype=torch.bool).roll(1, 0)
    reset[0] = True
    fresh = reset.cuda()
    for t in range(frames):
        env.worlds.copy_(states[t])
        env.project()
        if t in (0, frames-1):
            ids = env.ids()
            if not (ids.diff(dim=1) == 1).all():
                raise ValueError('inconsistent seat order')
            np.testing.assert_array_equal(env.select(env.scan(contact=True))[..., 12].flatten().cpu().numpy(),
                                          records[t, :, 0])
        rgb = env.view()
        if net is None:
            inputs['rgb'][t].copy_(rgb)
        else:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                f = net.patches(rgb)
            patches[t].copy_(f)
            motion[t].copy_(flow.live(rgb, fresh[t])[:, 0])
        if t % 128 == 0:
            check_free(f'frame {t}', 1600)
    print(seed, contacts(records))
    labels = annotations(snapshots, records, env.ffa)
    chosen = labels[..., 3].any(-1)
    near = np.abs((labels[..., 0]*labels[..., 3]).sum(-1)-160) < 16
    print('chosen visible', chosen.mean(), 'center fraction', near[chosen].mean())
    return dict(**inputs, reset=reset, labels=torch.from_numpy(labels),
                actions=torch.from_numpy(actions), records=torch.from_numpy(records))


def annotate(path):
    info = json.loads((path/'index.json').read_text())
    for i in range(info['shards']):
        states, actions, records = samples(info['worlds'], info['frames'], info['seed']+i,
                                          info.get('perturb', False), info.get('ffa', False))
        z = torch.load(path/f'{i}.pt', mmap=True, weights_only=True)
        np.testing.assert_array_equal(actions, z['actions'].numpy())
        np.testing.assert_array_equal(records, z['records'].numpy())
        labels = annotations(states, records, info.get('ffa', False))
        with (path/f'labels-{i}.pt').open('xb') as f:
            torch.save(torch.from_numpy(labels), f)
        tracked = labels[..., 3].any(-1)
        centered = tracked & (np.abs((labels[..., 0]*labels[..., 3]).sum(-1)-160) < 16)
        print(i, 'visible', round(records[..., 0].mean(), 3), 'tracked', round(tracked.mean(), 3),
              'within center 32 px', round(centered.sum()/tracked.sum(), 3))


def main(args):
    path = Path('/cache')/args.name
    if args.annotate:
        return annotate(path)
    limit(3200)
    path.mkdir(exist_ok=False)
    net = None if args.pixels else Network(args.checkpoint).requires_grad_(False)
    meta = dict(**vars(args), checkpoint_hash=digest(checkpoint_path(args.checkpoint)))
    with Renderer(TEAM_BUILD/'libeval.so', ASSET, 'de_dust2', args.worlds*DEFAULT_SEATS,
                  backend='optix') as renderer:
        env = environment(renderer, args.worlds, args.ffa)
        for i in range(args.shards):
            start = time.monotonic()
            data = collect(net, env, args.frames, args.seed+i, args.perturb)
            torch.save(data, path/'pending.pt')
            (path/'pending.pt').replace(path/f'{i}.pt')
            del data
            print('Saved shard', i, 'in', round(time.monotonic()-start, 2), 'seconds')
    (path/'index.json').write_text(json.dumps(meta, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--checkpoint', default='team63_dm_damage/500000')
    p.add_argument('--worlds', type=int, default=4)
    p.add_argument('--frames', type=int, default=384)
    p.add_argument('--shards', type=int, default=3)
    p.add_argument('--seed', type=int, default=714001)
    p.add_argument('--annotate', action='store_true')
    p.add_argument('--perturb', action='store_true')
    p.add_argument('--pixels', action='store_true')
    p.add_argument('--ffa', action='store_true')
    args = p.parse_args()
    if not args.name.isidentifier() or not (1 <= args.worlds <= 5 and 1 <= args.frames <= 960
                                            and 1 <= args.shards <= 32):
        p.error('supply a unique cache name and bounded dimensions')
    if args.annotate:
        main(args)
    else:
        with torch.cuda.stream(torch.cuda.Stream()):
            main(args)
