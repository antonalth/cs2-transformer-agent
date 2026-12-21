"""One-world 12v12 closed-loop evaluation with a mapped, read-only model pack."""
import argparse
import gc
import json

import numpy as np
import torch

from .dm_curriculum import DEFAULT_SEATS, LEVELS
from .rl_encounters import evaluate, INITIAL
from .rl_pilot import ASSET, Renderer, OUT
from .rl_suite import digest
from .round_env import load_scenes
from .round_policy import checkpoint_path
from .team_env import TEAM_BUILD, TeamWorlds
from .team_policy import Network, Actor

SETTINGS = dict(zip(('easy', 'medium', 'normal'), LEVELS, strict=True))
SETTINGS['original'] = (0, 0)
MIB = 1024**2


def check_free(stage, floor=1024):
    free = torch.cuda.mem_get_info()[0] // MIB
    print(stage, 'free MiB', free, 'torch reserved MiB', torch.cuda.memory_reserved() // MIB)
    if free < floor:
        raise RuntimeError('insufficient headroom for concurrent evaluation')


@torch.no_grad()
def score(env, checkpoint, label, seeds, root):
    model = Network(checkpoint)
    actor = Actor(model, env.rgb)
    check_free('policy')
    for seed in seeds:
        check_free('before world')
        actor.cache[0].zero_()
        actor.cache[1].zero_()
        evaluate(env, actor, seed, root, f'{label}-{seed}')
        check_free('after world')


@torch.no_grad()
def verify(checkpoint, root, lib):
    """Replay the first four seconds of the trainer's fixed 15v15 evaluation."""
    original = checkpoint_path(checkpoint).with_suffix('')
    previous = json.loads(original.with_name(original.name + '-dm.json').read_text())
    if (previous['worlds'], previous['learned_per_world']) != (3, 15):
        raise ValueError('expected a standard team evaluation')
    seed = previous['seed']
    with Renderer(lib, ASSET, 'de_dust2', 45, backend='optix') as renderer:
        env = TeamWorlds(renderer, load_scenes(), 3, dm=True, seats=15, inplace=True)
        env.start(seed)
        env.view()
        check_free('first render', 1792)
        actor = Actor(Network(checkpoint), env.rgb)
        check_free('policy')
        evaluate(env, actor, seed, root, 'replay', duration=4)
    with np.load(original.with_name(original.name + '-dm.npz'), allow_pickle=False) as saved, \
            np.load(root/'replay.npz', allow_pickle=False) as replay:
        for key in ('records', 'new_areas'):
            np.testing.assert_array_equal(replay[key], saved[key][:64])
    print('Matched all 64 steps for 45 POVs, including contacts, events and exploration.')


def main(args):
    torch.manual_seed(6405)
    budget = 1536 if args.verify else 1280
    torch.cuda.set_per_process_memory_fraction(budget*MIB/torch.cuda.get_device_properties(0).total_memory)
    check_free('startup', 4608)
    root = OUT/'persistent'/args.name
    root.mkdir(exist_ok=False, parents=True)
    lib = TEAM_BUILD/'libeval.so'
    if args.verify:
        return verify(args.checkpoint, root, lib)
    spacing, reaction = SETTINGS[args.level]
    dependencies = (lib, TEAM_BUILD/'libm6render.so', TEAM_BUILD/'optix_device.optixir',
                    TEAM_BUILD/'libeval_sim.so')
    meta = dict(**vars(args), seats=DEFAULT_SEATS, spacing=spacing, reaction=reaction or 12,
                checkpoint_hash=digest(checkpoint_path(args.checkpoint)),
                reference=INITIAL if args.compare else None,
                hashes={p.name: digest(p) for p in dependencies})
    bank = load_scenes()
    with Renderer(lib, ASSET, 'de_dust2', DEFAULT_SEATS, backend='optix') as renderer:
        check_free('loaded scene', 2048)
        env = TeamWorlds(renderer, bank, 1, dm=True, seats=DEFAULT_SEATS, inplace=True,
                         spacing=spacing, reaction=reaction)
        # Balance sides before inspecting any policy results.
        seeds, counts = [], [0, 0]
        for seed in range(args.seed, args.seed + 128):
            env.start(seed)
            side = int(env.extra[0, 1])
            if counts[side] < args.worlds//2:
                counts[side] += 1
                seeds.append(seed)
            if len(seeds) == args.worlds:
                break
        if len(seeds) != args.worlds:
            raise RuntimeError('unable to balance sides')
        meta['seeds'] = seeds
        (root/'run.json').write_text(json.dumps(meta, indent=2))
        print(meta)
        env.view()
        torch.cuda.synchronize()
        check_free('first render', 1792)
        score(env, args.checkpoint, 'policy', seeds, root)
        if args.compare:
            gc.collect()
            torch.cuda.empty_cache()
            score(env, INITIAL, 'initial', seeds, root)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--level', choices=SETTINGS)
    mode.add_argument('--verify', action='store_true', help='check parity against the saved 15v15 test')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--compare', action='store_true')
    p.add_argument('--seed', type=int, default=640501)
    p.add_argument('--worlds', type=int, choices=(2, 4, 6, 8), default=4)
    args = p.parse_args()
    if args.verify and args.compare:
        p.error('use --compare with --level')
    if not args.name.isidentifier() or not 0 <= args.seed < 2**32-128:
        p.error('supply a unique run identifier and valid seed')
    with torch.cuda.stream(torch.cuda.Stream()):
        main(args)
