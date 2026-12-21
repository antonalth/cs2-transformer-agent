"""Standard closed-loop suite with fixed episode IDs and independently seeded action draws."""

import argparse
from dataclasses import asdict
import hashlib
import json
import time

import numpy as np
import torch

from .decoder import Decoder
from .round_policy import checkpoint_path, restore
from .rl_pilot import (
    BATCH,
    BUILD,
    ASSET,
    Display,
    Renderer,
    StateArena,
    WORK,
    MODEL,
    VISION,
    OUT,
    compile_bridge,
    load,
    encoder,
    Features,
    read,
    bank,
)

PRESETS = dict(
    greedy=Decoder(temp=0.0),
    sample=Decoder(),
    move=Decoder(hold='move'),
    held=Decoder(hold='all'),
    cool=Decoder(temp=0.7),
)
PREFIXES = {f'human{s}': 16 * s for s in (1, 2, 3, 5)}
MODES = {'duel': 0, 'full': 4, 'team': 2}
SHORT = (16, 32, 48, 80)
LONG = (20, 30, 80, 160, 320, 480)
COLUMNS = (
    'eligible',
    'ticks',
    'win',
    'loss',
    'done',
    'reward',
    'path',
    'displacement',
    'turn',
    'move_ticks',
    'switches',
    'primary_ticks',
    'stationary',
    'pitch_limit',
    'camera_change',
    'stalled_seconds',
    'whole_seconds',
    'last_second_displacement',
    'cache_frames',
)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def start(env, actor, case, bank_data, offset, reset_seed):
    if actor:
        actor.reset.fill_(True)
    if case in MODES:
        env.reset(reset_seed, MODES[case])
        alive = (env.observe()[:, :90].view(BATCH, 10, 9)[..., 7] > 0).sum(1)
        if not (alive == (10 if case == 'team' else 2)).all():
            raise ValueError(f'wrong simulator reset {case}')
        return BATCH
    state, stats, frames = bank_data[PREFIXES[case]]
    n = len(state)
    idx = torch.arange(offset, offset + BATCH, device='cuda') % n
    env.renderer.env.copy_(state[idx])
    env.stats.copy_(stats[idx])
    if actor:
        for image in frames[idx].unbind(1):
            env.rgb.copy_(image)
            actor.decide()
    return min(n - offset, BATCH)


def run(env, actor, head, decoder, policy, seed, cuts, prefix):
    """Stop scoring a lane at the first terminal. Time limits never imply a loss."""
    rng = torch.Generator(device='cuda').manual_seed(seed)
    initial = env.stats.clone()
    eligible = ~initial[:, 5].bool()
    origin = env.observe()[:, :2].clone()
    prev_pos = origin
    zero = torch.zeros(BATCH, device='cuda')
    switches, primary, jitter, stalled, whole, latest = [zero.clone() for _ in range(6)]
    prev = None
    rows = []
    for frame in range(1, cuts[-1] + 1):
        tick0 = env.stats[:, 0].clone()
        if policy == 'native':
            act = env.reference(env.idle, 7)[..., :11]
        elif policy == 'idle':
            act = env.idle
            env.advance(act)
        else:
            env.view()
            act = head.predict(actor.decide(), decoder, rng)
            env.advance(act)
        s = env.stats
        count = s[:, 0] - tick0
        valid = torch.arange(4, device='cuda') < count[:, None]
        primary += (act[..., 9] * valid).sum(1)
        # Exclude the transition from the human to the policy.
        prior = torch.cat((act[:, :1] if prev is None else prev, act[:, :-1]), 1)
        switches += (((act[..., 2:4] != prior[..., 2:4]).any(-1)) & valid).sum(1)
        jitter += ((act[..., :2] - prior[..., :2]).abs().sum(-1) * valid).sum(1)
        prev = act[:, -1:].clone()
        ticks = s[:, 0] - initial[:, 0]
        if frame % 16 == 0:
            live = ticks == frame * 4
            dist = (s[:, 8:10] - prev_pos).norm(dim=1)
            latest = torch.where(live, dist, latest)
            stalled += live & (dist < 10)
            whole += live
            prev_pos = s[:, 8:10].clone()
        if frame in cuts:
            delta = s - initial
            cache = actor.cache[1].float() if actor else zero
            if actor and not (cache == frame + prefix).all():
                raise RuntimeError('history was interrupted')
            metrics = torch.stack(
                (
                    eligible,
                    ticks,
                    s[:, 6],
                    s[:, 7],
                    s[:, 5],
                    delta[:, 4],
                    delta[:, 1],
                    (s[:, 8:10] - origin).norm(dim=1),
                    delta[:, 2],
                    delta[:, 14],
                    switches,
                    primary,
                    delta[:, 3],
                    delta[:, 15],
                    jitter,
                    stalled,
                    whole,
                    latest,
                    (ticks / 4).ceil() + prefix if actor else zero,
                ),
                1,
            )
            rows.append(metrics.masked_fill(~eligible[:, None], 0))
    return torch.stack(rows, 1)


@torch.no_grad()
def main(args):
    out = OUT / 'suite'
    out.mkdir(exist_ok=True)
    file = out / f'{args.name}.npz'
    if file.exists():
        raise FileExistsError(file)
    controls = args.policy in ('idle', 'native')
    decoder = PRESETS.get(args.decoder, Decoder())
    head_path = vision_weights = None
    actor = head = None
    if not controls:
        net = load(MODEL).requires_grad_(False)
        head = net.chunk
        if args.policy != 'bc':
            head_path = checkpoint_path(args.policy)
            saved = torch.load(head_path, map_location='cpu', weights_only=True)
            if 'provenance' in saved and saved['provenance'][MODEL.name] != digest(MODEL):
                raise ValueError('checkpoint base model mismatch')
            if 'vision' in saved:
                net.load_state_dict(saved['policy'])
                vision_weights = saved['vision']
            else:
                restore(net, saved)
            if args.decoder == 'auto':
                decoder = Decoder.from_checkpoint(saved)
        for block in net.blocks:
            block.packed_decode = True
    prefix_path = OUT / 'prefix.npz'
    meta = dict(
        version=1,
        map='de_dust2',
        batch=BATCH,
        columns=COLUMNS,
        args=vars(args),
        decoder=None if controls else asdict(decoder),
        model=digest(MODEL),
        head=digest(head_path) if head_path else None,
        sim=digest(BUILD / 'libm6sim.so'),
        renderer=digest(BUILD / 'libm6render.so'),
        cuts={},
        starts={},
        ids={},
    )
    print(args, decoder)
    with Renderer(BUILD / 'libm6render.so', ASSET, 'de_dust2', BATCH, backend='optix') as r:
        env = StateArena(r, BUILD / 'libm6sim.so', vary=True)
        env.display = Display(r, WORK, mesh=True)
        env.check_state(6100)
        env.verify(6100)
        if not controls:
            actor = Features(net, encoder(VISION, weights=vision_weights), env.rgb)
        branches = {}
        if any(c in PREFIXES for c in args.cases):
            info, data = read(prefix_path)
            meta['prefix_sha'] = digest(prefix_path)
            meta['episodes'] = info
            branches = bank(env, compile_bridge(), data, 771000, prefixes=tuple(PREFIXES.values()))
        results = {}
        for case in args.cases:
            start_time = time.monotonic()
            cuts = LONG if case in ('full', 'team') else SHORT
            n = len(info) if case in PREFIXES else args.duels if case == 'duel' else args.rounds
            meta['cuts'][case] = cuts
            meta['starts'][case], meta['ids'][case] = [], []
            chunks = []
            for offset in range(0, n, BATCH):
                seed = args.seed + 10000 * MODES.get(case, 1) + offset
                count = min(start(env, actor, case, branches, offset, seed), n - offset)
                fingerprint = hashlib.sha256(env.renderer.env[:count].cpu().numpy().tobytes()).hexdigest()
                meta['starts'][case].append(fingerprint)
                meta['ids'][case].append([seed, offset, count])
                draws = 1700000 + seed
                row = run(env, actor, head, decoder, args.policy, draws, cuts, PREFIXES.get(case, 0))
                chunks.append(row[:count])
            arr = torch.cat(chunks).cpu().numpy()
            assert np.isfinite(arr).all() and len(arr) == n
            assert (arr[:, :, 1] <= 4 * np.array(cuts)).all()
            assert (arr[:, :, 2] + arr[:, :, 3] <= arr[:, :, 4]).all()
            results[case] = arr
            final = arr[:, -1]
            print(
                case,
                'eligible, ticks, W, L, done',
                final[:, :5].sum(0),
                'seconds',
                round(time.monotonic() - start_time, 2),
            )
    temp = file.with_suffix('.tmp.npz')
    np.savez(temp, info=json.dumps(meta, allow_nan=False), **results)
    temp.replace(file)
    print('saved', file)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--policy', default='bc', help='bc, idle, native, pilot name or run/milestone')
    p.add_argument('--decoder', choices=['auto', *PRESETS], default='auto')
    p.add_argument(
        '--cases', nargs='+', choices=[*MODES, *PREFIXES], default=['duel', *PREFIXES, 'full', 'team']
    )
    p.add_argument('--duels', type=int, default=256)
    p.add_argument('--rounds', type=int, default=64)
    p.add_argument('--seed', type=int, default=910000)
    args = p.parse_args()
    if not args.name.isidentifier() or min(args.duels, args.rounds) < 1:
        p.error('supply simple identifiers and positive episode counts')
    with torch.cuda.stream(torch.cuda.Stream()):
        main(args)
