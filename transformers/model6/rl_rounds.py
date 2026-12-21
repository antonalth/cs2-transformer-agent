"""Model 6.2. Persistent on-policy Dust II experiments in the offline simulator."""
import argparse
from copy import copy
from dataclasses import asdict
import json
import time

import numpy as np
import torch

from .decoder import execute
from .rl_pilot import ASSET, BUILD, MODEL, OUT, VISION, Features, Renderer, encoder, load
from .rl_suite import digest
from .round_env import KINDS, REASONS, Worlds, load_scenes, verify_worlds
from .round_policy import ARMS, DECODER, Learner, RoundActor, checkpoint_path, finish, replay_clips, restore

MILESTONES = (100_000, 500_000, 1_000_000, 2_000_000, 5_000_000, 10_000_000)


def eval_worlds(renderer, bank, seats):
    # Share only the map and scratch view storage. No training world,
    # generator, actor history or pending observation is mutated by eval.
    r = copy(renderer)
    r.env = renderer.env[:64*seats]
    return Worlds(r, bank, seats)


class Stream:
    def __init__(self, env, actor, args):
        self.env, self.actor = env, actor
        self.generator = torch.Generator(device='cuda').manual_seed(args.seed)
        self.temporal = args.arm in ('temporal', 'replay')
        self.scale = env.stats.new_tensor([2000, 2000, 300, 180, 90, 1, 3, 100, 1] * 10)
        kinds = [3] * env.count if args.arm == 'round' else [i % 4 for i in range(env.count)]
        env.start(kinds, args.seed + 730000)
        actor.reset.fill_(True)
        self.next = self.observe()

    @torch.no_grad()
    def observe(self):
        e = self.env
        e.project()
        e.view()
        features = self.actor.decide()
        state = torch.cat((e.observe()[:, :90]/self.scale, e.extra), -1)
        return (features if self.temporal else features[:1]), state

    @torch.no_grad()
    def collect(self, steps):
        # The bootstrap is already in the KV cache. Reuse its inputs and
        # refresh just its readout under the new weights. Never replay a frame.
        features, state = self.next
        if self.temporal:
            features = (finish(self.actor.model, features[1:]), *features[1:])
        history = [x.new_empty((steps+1, *x.shape)) for x in features]
        privileged = state.new_empty((steps+1, *state.shape))
        raw = self.env.idle.new_empty((steps, *self.env.idle.shape))
        events = state.new_empty(steps, self.env.n, 8)
        for t in range(steps+1):
            for dst, x in zip(history, features):
                dst[t].copy_(x)
            privileged[t].copy_(state)
            if t == steps:
                break
            u = DECODER.draw(self.actor.model.chunk(features[0]), self.generator)
            raw[t].copy_(u)
            events[t].copy_(self.env.play(execute(u)))
            self.actor.reset.copy_(events[t, :, 1])
            self.env.reset_done()
            features, state = self.observe()
        self.next = features, state
        return history, privileged, raw, events


@torch.no_grad()
def verify_stream(env, actor, args):
    # Same seed, controls, policy and observations on both sides of a cut.
    a = Stream(env, actor, args)
    whole = a.collect(11)
    expected = env.worlds.clone(), actor.cache[1].clone()
    b = Stream(env, actor, args)
    left = b.collect(4)
    right = b.collect(7)
    for i, orig in enumerate((whole[0][0], *whole[1:])):
        p = (left[0][0], *left[1:])[i]
        q = (right[0][0], *right[1:])[i]
        torch.testing.assert_close(orig, torch.cat([p[:-1] if i < 2 else p, q]), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(expected[0], env.worlds)
    torch.testing.assert_close(expected[1], actor.cache[1])
    if a.temporal:
        h, *inputs = whole[0]
        torch.testing.assert_close(finish(actor.model, [x[1] for x in inputs]), h[1], atol=1e-5, rtol=1e-5)
    print('split rollout parity passed')


@torch.no_grad()
def evaluate(env, actor, net, controller, dest, tag):
    """Fixed seeds and decoder. Use a separate actor cache, RNG and world storage."""
    cases = (0, 4, 3) if env.seats == 1 else (3,)
    rows = {}
    for kind in cases:
        env.start([kind]*env.count, 920100 + kind)
        if actor is not None:
            actor.reset.fill_(True)
        rng = torch.Generator(device='cuda').manual_seed(971111 + kind)
        results = torch.zeros_like(env.events)
        elapsed = torch.zeros_like(results[:, 0])
        for frame in range(128 if kind == 0 else 155*16+1):
            if controller == 'policy':
                env.project()
                env.view()
                u = DECODER(net.chunk(actor.decide()), rng)
            else:
                u = env.idle
            event = env.play(u, native=controller == 'native')
            elapsed.add_(event[:, 0])
            results.add_(event * event[:, 1:2])
            if frame % 64 == 63 and results[:, 1].all().item():
                break
        data = results.cpu().numpy()
        if not (data[:, 1] == 1).all() or (data[:, 3] == 6).any():
            raise RuntimeError(f'incomplete or duplicate {KINDS[kind]} results')
        if kind in (3, 4) and not (abs(data[:, 2]) == 1).all():
            raise RuntimeError('team round without winner')
        data[:, 0] = elapsed.cpu().numpy()
        np.save(dest / f'{tag}-{KINDS[kind]}.npy', data)
        first = data[::env.seats]
        rows[KINDS[kind]] = {
            'worlds': len(first), 'wins': int((first[:, 2] > 0).sum()),
            'losses': int((first[:, 2] < 0).sum()), 'seconds': float(first[:, 4].mean()/64),
            'by_side': [[int(((first[:, 5] == s) & (first[:, 2] == result)).sum())
                         for result in (1, -1, 0)] for s in (0, 1)],
            'reasons': {name: int((first[:, 3] == i).sum()) for i, name in enumerate(REASONS) if i},
        }
        print('eval', tag, KINDS[kind], rows[KINDS[kind]], flush=True)
    (dest / f'{tag}.json').write_text(json.dumps(rows, indent=2))
    return rows


def save(path, learner, meta, decisions, update):
    net = learner.net
    snapshot = dict(head=net.chunk.state_dict(), args=meta['args'], decisions=decisions,
                    update=update, provenance=meta['hashes'])
    if learner.temporal:
        snapshot['temporal'] = learner.tail.state_dict()
    temp = path.with_suffix('.tmp')
    torch.save(snapshot, temp)
    temp.replace(path)


def train(args, env, actor, evaluator, learner, dest, meta):
    stream = Stream(env, actor, args)
    kinds = env.kind.long().repeat_interleave(env.seats)
    milestones = [m for m in MILESTONES if m < args.decisions] + [args.decisions]
    total = update = 0
    elapsed = 0.
    torch.cuda.synchronize()
    with (dest / 'train.jsonl').open('x') as log:
        while milestones:
            start = time.monotonic()
            # Keep checkpoints close to the active budget without taking
            # noisy PPO updates on a handful of samples at a boundary.
            remaining = milestones[0] - total
            steps = args.steps if args.benchmark else min(args.steps, max(32, (remaining + env.n - 1)//env.n))
            batch = stream.collect(steps)
            events = batch[-1]
            active = (events[:, :, 0] > 0)
            unfreeze = learner.temporal and total >= args.unfreeze
            if args.benchmark and learner.temporal:
                # The captured actor must see in-place parameter updates.
                torch.testing.assert_close(finish(actor.model, [x[1] for x in batch[0][1:]]),
                                           batch[0][0][1], atol=1e-5, rtol=1e-5)
            stats = learner.update(batch, kinds, unfreeze)
            first = events[:, ::env.seats]
            by_kind = torch.zeros(4, device=events.device, dtype=torch.long)
            by_kind.scatter_add_(0, kinds, active.sum(0))
            count = by_kind.tolist()
            total += sum(count)
            update += 1
            invalid = (first[..., 3] == 6) | ((first[..., 1] > 0) & (first[..., 3] == 0))
            if invalid.any():
                raise RuntimeError('watchdog or unknown round reason')
            stats.update(
                active=count, decisions=total, update=update, train_temporal=unfreeze,
                wins=int((first[..., 2] > 0).sum()), losses=int((first[..., 2] < 0).sum()),
                draws=int(((first[..., 1] > 0) & (first[..., 2] == 0)).sum()),
                max_round_s=float(first[..., 4].max())/64,
                cache_frames=int(actor.cache[1].max()), peak_gb=torch.cuda.max_memory_allocated()/1e9)
            del batch
            torch.cuda.synchronize()
            elapsed += time.monotonic() - start
            stats.update(seconds=elapsed, decisions_s=total/elapsed)
            print(json.dumps(stats, allow_nan=False), file=log, flush=True)
            if update < 4 or update % 10 == 0 or args.benchmark:
                print(stats)
            if args.benchmark:
                if update == args.benchmark:
                    save(dest / 'smoke.pt', learner, meta, total, update)
                    break
            while not args.benchmark and milestones and total >= milestones[0]:
                tag = str(milestones.pop(0))
                save(dest / f'{tag}.pt', learner, meta, total, update)
                print('checkpoint', tag, stats)
                if evaluator:
                    evaluate(*evaluator, actor.model, 'policy', dest, tag)


def main(args):
    torch.manual_seed(args.seed)
    dest = OUT / 'persistent' / args.name
    dest.mkdir(exist_ok=False, parents=True)
    hashes = {f.name: digest(f) for f in (MODEL, OUT/'mix.pt', OUT/'rounds.npz', BUILD/'librounds.so',
                                          BUILD/'libm6render.so')}
    meta = dict(args={**vars(args), **asdict(DECODER)}, hashes=hashes)
    (dest/'run.json').write_text(json.dumps(meta, indent=2))
    print(meta)
    bank = load_scenes()
    with Renderer(BUILD / 'libm6render.so', ASSET, 'de_dust2', args.worlds*args.seats, backend='optix') as r:
        if args.verify:
            verify_worlds(r, bank)
        env = Worlds(r, bank, args.seats)
        if args.control in ('native', 'idle'):
            evaluate(env, None, None, args.control, dest, args.control)
            return
        net = load(MODEL).requires_grad_(False)
        saved = torch.load(checkpoint_path(args.checkpoint), map_location='cpu', weights_only=True)
        if 'provenance' in saved and saved['provenance'] != hashes:
            raise ValueError('checkpoint inputs have changed')
        restore(net, saved)
        for block in net.blocks:
            block.packed_decode = True
        vision = encoder(VISION)
        with torch.no_grad():
            if args.control == 'policy':
                evaluate(env, Features(net, vision, env.rgb), net, 'policy', dest, 'policy')
                return
            actor = RoundActor(net, vision, env.rgb)
            if args.verify:
                verify_stream(env, actor, args)
            replay = replay_clips(env, actor) if args.arm == 'replay' else None
            evaluator = None
            if not args.benchmark:
                other = eval_worlds(r, bank, args.seats)
                evaluator = (other, Features(net, vision, other.rgb))
        learner = Learner(net, args, replay)
        train(args, env, actor, evaluator, learner, dest, meta)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--arm', choices=ARMS, default='mixed')
    p.add_argument('--control', choices=('idle', 'native', 'policy'))
    p.add_argument('--checkpoint', default='mix', help='initial checkpoint for standalone policy evaluation')
    p.add_argument('--worlds', type=int, default=64)
    p.add_argument('--seats', type=int, default=1)
    p.add_argument('--seed', type=int, default=7611)
    p.add_argument('--steps', type=int, default=128)
    p.add_argument('--lr', type=float, default=3e-5)
    p.add_argument('--temporal-lr', type=float, default=2e-6)
    p.add_argument('--unfreeze', type=int, default=100_000)
    p.add_argument('--decisions', type=int, default=10_000_000)
    p.add_argument('--benchmark', type=int, default=0, metavar='UPDATES')
    p.add_argument('--verify', action='store_true')
    args = p.parse_args()
    if args.checkpoint != 'mix' and args.control != 'policy':
        p.error('override the checkpoint only for policy evaluation')
    if (not args.name.isidentifier() or not 1 <= args.seats <= 5 or min(args.worlds, args.steps,
            args.decisions) < 1 or args.benchmark < 0 or args.unfreeze < 0):
        p.error('invalid run name or dimensions')
    if not args.control and args.arm != 'round' and (args.worlds % 4 or args.seats != 1):
        p.error('mixed training requires one learner per world and a multiple of four worlds')
    with torch.cuda.stream(torch.cuda.Stream()):
        main(args)
