"""Paired evolution strategy for a small residual on the frozen solo RGB policy."""
import argparse
from datetime import timedelta
import json
import os

import numpy as np
import torch
import torch.distributed as dist

from .decoder import Decoder
from .dm_local import Calibration
from .dm_steering import Steering
from .rl_dm_cache import environment, limit
from .rl_dm_behavior import life_scores
from .rl_dm_routes import load_routes, progress, sequences
from .rl_dm_score import make_actor, make_steering, ffa_counts
from .rl_encounters import evaluate
from .rl_pilot import ASSET, Renderer, OUT
from .rl_suite import digest
from .round_policy import DECODER, checkpoint_path
from .team_env import TEAM_BUILD, DM_BUILD
from .team_policy import Network

# Optimize in units of comparable initial variation. The last two coefficients
# select which decisions are delegated to the recurrent policy.
CENTER = np.array([0., -.65, 0., 0., 0., 0., -.4, 0., 0., 0., 0., .15, 2.])
SCALE = np.array([.12, .28, .065, .085, 1.4, 1.5, .47, 1.3, .4, .75, .36, .34, .6])


def candidates(center, directions, start=CENTER):
    delta = directions*SCALE
    return np.stack((center+delta, center-delta), 1).clip(start-2.5*SCALE, start+2.5*SCALE)


def gradient(values, directions):
    # Each pair has the same spawn, native roster and decoder random stream.
    diff = values[:, 0]-values[:, 1]
    clipped = np.clip(diff/max(.2, diff.std()), -2., 2.)
    return (directions*clipped[..., None]).reshape(-1, directions.shape[-1]).mean(0)


def standing_reward(board, players):
    """Centered share of opponents beaten, with half a point for sole first."""
    return .5 - (board['rank']-1)/(players-1) + .5*board['first']


def objective(path, routes, repeat=0., rank_weight=0.):
    boards = []
    with np.load(path) as raw:
        r, pos = raw['records'], raw['positions']
        eliminations = raw['eliminations']
        ffa_counts(eliminations, raw['outcome'], r, 1, boards=boards)
        camera = raw['camera']
    supported, novel = progress(pos, r, routes)
    paths = sequences(pos, r, novel)
    motion = camera.transpose(0, 2, 1, 3).reshape(-1, r.shape[1], 2)
    valid = (np.arange(4)[None, :, None] < r[:, None, :, 5]).reshape(-1, r.shape[1])
    pairs = valid[:-1] & valid[1:]
    pairs[3::4] &= r[:-1, :, 4] == 0
    excess = (np.linalg.norm(np.diff(motion, axis=0), axis=-1)-6).clip(0, 5)
    _, damage, _, k, d, _ = r.sum(0).T
    value = k + .33*damage/100 - .38*d + .03*supported.sum(0) + .04*paths.sum(0)
    if repeat:
        _, scored = life_scores(r)
        value += repeat*(k-scored)
    if rank_weight:
        value += rank_weight*standing_reward(boards[0], eliminations.shape[-1])
    return value - .04*(excess*pairs).sum(0)


@torch.no_grad()
def train(args, renderer, root, rank):
    limit(3900)
    bundle = torch.load(checkpoint_path(args.checkpoint), map_location='cpu', weights_only=True, mmap=True)
    dm = bundle['dm']
    if args.smooth is not None:
        dm['steering']['smooth'] = args.smooth
    for key in ('focus', 'threshold', 'gain', 'travel_camera'):
        if getattr(args, key) is not None:
            dm[key] = getattr(args, key)
    cfg = argparse.Namespace(**dm)
    settings = Steering(**dm['steering'])
    decoder = Decoder(temp=cfg.temp, sigma=cfg.sigma, hold=DECODER.hold) if cfg.sample else Decoder(temp=0., sigma=0.)
    env = environment(renderer, args.worlds, True, 12, True, 'normal')
    coefficients = torch.zeros(args.worlds, len(CENTER), device='cuda')
    adapter = Calibration(coefficients[:, :-2], coefficients[:, -2:].unbind(-1))
    net = Network(args.checkpoint).requires_grad_(False)
    actor = make_actor(net, env.rgb, dm['local'], cfg, adapter)
    steer = make_steering(actor, decoder, settings, dm.get('temporal_head'), cfg)
    routes = load_routes()
    rng = np.random.default_rng(args.seed)
    start = CENTER.copy()
    if dm.get('adapt') is not None:
        start = np.array([*dm['adapt'], *(dm.get('gate') or CENTER[-2:])], dtype=float)
        if start.shape != CENTER.shape:
            raise ValueError('incompatible starting adapter')
    center = start.copy()
    if rank == 0:
        (root/'start.json').write_text(json.dumps(start.tolist()))
    smooth = np.zeros_like(center)
    history = []
    for step in range(args.steps):
        directions = rng.standard_normal((2, args.worlds, len(CENTER)))
        weights = candidates(center, directions*args.radius*(1.-.55*step/args.steps), start)
        coefficients.copy_(torch.from_numpy(weights[rank//2, rank%2]))
        if dm.get('temporal_head') is not None:
            steer.reset_match()
        for cache in actor.cache:
            cache.zero_()
        seed = args.seed + 2*step + rank//2
        tag = f'iter{step:03d}_r{rank}'
        evaluate(env, actor, seed, root, tag, duration=args.duration, decoder=decoder, trace=True,
                 steering=steer, camera_trace=True)
        values = torch.from_numpy(objective(root/f'{tag}.npz', routes, args.repeat, args.rank_weight))
        results = [torch.empty_like(values) for _ in range(4)]
        dist.all_gather(results, values)
        scores = torch.stack(results).numpy().reshape(2, 2, -1)
        g = gradient(scores, directions)
        smooth = .55*smooth + .45*g
        update = smooth/max(.08, np.linalg.norm(smooth))
        center += SCALE*args.lr*update
        center = center.clip(start-2*SCALE, start+2*SCALE)
        history.append(center.copy())
        if rank == 0:
            row = dict(step=step+1, center=center.tolist(), score=float(scores.mean()), gradient=g.tolist())
            with (root/'iterations.jsonl').open('a') as log:
                print(json.dumps(row, allow_nan=False), file=log)
            print(row)
    if rank == 0:
        average = np.mean(history[-max(1, args.steps//3):], 0).tolist()
        dm.update(adapt=average[:-2], gate=average[-2:], search=vars(args), base=args.checkpoint)
        torch.save(bundle, root/'pending.pt')
        (root/'pending.pt').replace(root/f"{bundle['decisions']}.pt")


def main(args):
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('gloo', timeout=timedelta(seconds=150))
    try:
        if dist.get_world_size() != 4 or dist.get_rank() != rank:
            raise ValueError('expected four local workers')
        root = OUT/'persistent'/args.name
        if rank == 0:
            root.mkdir(exist_ok=False)
            meta = dict(**vars(args), checkpoint_hash=digest(checkpoint_path(args.checkpoint)),
                        simulator_hash=digest(DM_BUILD/'libffa.so'), scale=SCALE.tolist())
            (root/'run.json').write_text(json.dumps(meta, indent=2))
        dist.barrier()
        with torch.cuda.stream(torch.cuda.Stream()), Renderer(
                TEAM_BUILD/'libeval.so', ASSET, 'de_dust2', args.worlds, backend='optix') as renderer:
            train(args, renderer, root, rank)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--checkpoint', default='dm75_matched_medium/153600')
    parser.add_argument('--worlds', type=int, default=48, choices=range(2, 61))
    parser.add_argument('--seed', type=int, default=852001)
    parser.add_argument('--steps', type=int, default=16, choices=range(1, 101))
    parser.add_argument('--duration', type=int, default=12, choices=range(2, 61))
    parser.add_argument('--lr', type=float, default=.6)
    parser.add_argument('--repeat', type=float, default=0.)
    parser.add_argument('--rank-weight', type=float, default=0.)
    parser.add_argument('--focus', type=float)
    parser.add_argument('--threshold', type=float)
    parser.add_argument('--gain', type=float)
    parser.add_argument('--travel-camera', type=float)
    parser.add_argument('--smooth', type=float)
    parser.add_argument('--radius', type=float, default=1.)
    args = parser.parse_args()
    if (not 0 <= args.rank_weight <= 10 or (args.focus is not None and not 0 <= args.focus <= 10)
            or (args.threshold is not None and not np.isfinite(args.threshold))
            or (args.gain is not None and not 0 <= args.gain <= 4)
            or (args.travel_camera is not None and not 0 <= args.travel_camera <= 1)):
        parser.error('invalid rank reward or decoder settings')
    if not args.name.isidentifier() or not (0 < args.lr <= 2 and 0 <= args.repeat <= 2 and 0 < args.radius <= 2):
        parser.error('invalid run name or learning rate')
    main(args)
