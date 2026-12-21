"""One frozen 60-second student, four matched head fits and self-fed evaluations."""
import argparse
from datetime import timedelta
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist

from .action_heads import ARMS, Rollout, examples, make, objective, targets
from .fast import capture
from .index import digest
from .loop import summary
from .motion import Motion
from .plan import pack
from .plan_score import metrics
from .policy import labels
from .pov_display import Display
from .render import Renderer
from .seven_real import CACHE
from .seven_score import bootstrap
from .student_data import encoder
from .student_train import load
from .teacher_loop import StateArena
from .wsd_data import FRAMES, HOUR, WORLD, ROOT, WORK, Vision, identity, layout, schedule
from .wsd_motion import FusedMotion
from .wsd_step import boundaries

BUILD = WORK/'build/viewmodel'
ASSET = Path('/assets/de_dust2.cs2map')


def log(args, stage, **fields):
    line = json.dumps(dict(stage=stage, rank=args.rank, **fields), allow_nan=False)
    print(line, flush=True)
    with (args.out/f'{args.rank}.jsonl').open('a') as f:
        print(line, file=f)


def shared(value):
    rows = [None]*WORLD
    dist.all_gather_object(rows, value)
    if any(v != value for v in rows):
        raise ValueError(f'unmatched experiment {rows}')


@torch.no_grad()
def prepare(args, net, rows):
    lanes, frames = schedule(rows, args.seed, args.hours)
    clips = json.loads((CACHE/'clips.json').read_bytes())
    stamp = identity(lanes)
    shared((stamp, digest((CACHE/'clips.json').read_bytes())))
    vision = Vision(args.vision, args.seed, args.rank, 0, motion_cls=FusedMotion)
    del vision.shared
    lane = lanes[args.rank]
    pos = torch.empty(1, FRAMES, dtype=torch.int32, device='cuda')
    live = torch.empty(FRAMES, dtype=torch.bool, device='cuda')
    records = []
    for item, (p, f, a) in zip(lane, vision.stream_local(lane), strict=True):
        if not item.frames:
            continue
        ends = torch.tensor([4*n for n in layout(item)]+[item.frames], dtype=torch.int32, device='cuda')
        boundaries(f, ends, pos, live)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            h = net.observe(p[None], None, None, motion=f[None], packed=(ends[:-1], pos))
        y = a[:item.frames].cpu()
        prior, remaining = examples(y, [s[2] for _, s in item.samples])
        records.append(dict(h=h[0, :len(y)].float().cpu(), actions=y, previous=prior, remaining=remaining))
    shard = {k: torch.cat([r[k] for r in records]) for k in records[0]}
    torch.save(shard, args.out/f'train{args.rank}.pt')
    log(args, 'features', schedule=stamp, hours=int(frames[-1])/HOUR, frames=int(frames[-1]),
        clips=sum(len(p.samples) for l in lanes for p in l),
        demos=len({d['sha'] for l in lanes for p in l for d, _ in p.samples}))
    real = []
    for i in range(args.rank, len(clips), WORLD):
        with np.load(CACHE/clips[i]['file']) as z:
            rgb = torch.tensor(z['rgb'], device='cuda')
            raw, keys = (torch.tensor(z[k]) for k in ('mouse', 'keys'))
        vision.features(rgb)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            h = net.features(vision.local[0][None], vision.local[1][None])[0][0]
        real.append((i, h.float().cpu(), raw, pack(labels(raw, keys))))
    torch.save(real, args.out/f'real{args.rank}.pt')
    return int(frames[-1])


def read(args, name):
    return [torch.load(args.out/f'{name}{r}.pt', map_location='cpu', weights_only=True)
            for r in range(WORLD)]


def train(args, head, n):
    shards = read(args, 'train')
    data = {k: torch.cat([x[k] for x in shards]).cuda() for k in shards[0]}
    if len(data['h']) != n:
        raise ValueError('incomplete training features')
    rng = torch.Generator().manual_seed(args.seed)
    order = torch.cat([torch.randperm(n, generator=rng)
                       for _ in range(math.ceil(args.steps*args.batch/n))])[:args.steps*args.batch]
    stamp = digest(order.numpy().tobytes())
    shared(stamp)
    order = order.view(args.steps, args.batch).cuda()
    idx = order[0].clone()
    rate = torch.zeros((), device='cuda')
    opt = torch.optim.AdamW(head.parameters(), lr=rate, betas=(.9, .95), weight_decay=.05,
                            fused=True, capturable=True)
    stats = torch.zeros(args.steps, device='cuda')

    def update():
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            loss = objective(head, data['h'][idx], data['previous'][idx], *targets(data, idx))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.)
        opt.step()
        return loss.detach()

    torch.cuda.synchronize()
    start = time.monotonic()
    for i in range(args.steps):
        idx.copy_(order[i])
        rate.fill_(args.lr*min(1., (i+1)/min(150, args.steps*.1), (args.steps-i)/(args.steps*.15)))
        if i == 12:
            replay = capture(update)
        stats[i].copy_(update() if i < 12 else replay())
        if (i+1) % 500 == 0:
            log(args, 'update', step=i+1, loss=stats[i-49:i+1].mean().item())
    torch.cuda.synchronize()
    elapsed = time.monotonic()-start
    if not stats.isfinite().all() or any(int(v['step']) != args.steps for v in opt.state.values()):
        raise RuntimeError('invalid head fit')
    log(args, 'fit', arm=args.arm, order=stamp, parameters=sum(p.numel() for p in head.parameters()),
        first=stats[:25].mean().item(), last=stats[-25:].mean().item(), seconds=elapsed,
        examples_per_second=args.batch*args.steps/elapsed)
    torch.save(dict(arm=args.arm, checkpoint=args.checkpoint, sha=args.sha, seed=args.seed,
                    steps=args.steps, batch=args.batch, lr=args.lr, head=head.state_dict()),
               args.out/f'{args.arm}.pt')


def actor_step(rollout, h, reset):
    def decode():
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return rollout(h, reset, full=True)
    for _ in range(3):
        decode()
    return capture(decode)


@torch.no_grad()
def recorded(args, name, head, commit, sample):
    rows = sorted(v for shard in read(args, 'real') for v in shard)
    clips = json.loads((CACHE/'clips.json').read_bytes())
    assert [r[0] for r in rows] == list(range(len(clips)))
    features, raw, target = [torch.stack(xs).cuda() for xs in list(zip(*rows))[1:]]
    h = torch.zeros_like(features[:, 0]).contiguous()
    reset = torch.ones(len(h), device='cuda', dtype=torch.bool)
    # Keep the mutable prior and prefix buffers alive for the lifetime of the graph.
    rollout = Rollout(head, len(h), h.device, commit, sample)
    decode = actor_step(rollout, h, reset)
    if sample:
        torch.cuda.manual_seed(args.seed)
    else:
        reference = Rollout(head, len(h), h.device, commit)
        for i in range(5):
            reset.fill_(i == 0)
            h.copy_(features[:, i])
            with torch.autocast('cuda', dtype=torch.bfloat16):
                expected = reference(h, reset, full=True)
            torch.testing.assert_close(decode(), expected, rtol=1e-4, atol=1e-4)
    predictions = []
    torch.cuda.synchronize()
    start = time.monotonic()
    for i, frame in enumerate(features.unbind(1)):
        reset.fill_(i == 0)
        h.copy_(frame)
        predictions.append(decode().clone())
    torch.cuda.synchronize()
    seconds = time.monotonic()-start
    plans = torch.stack(predictions, 1)
    if not plans.isfinite().all():
        raise ValueError('nonfinite recorded controls')
    pred = plans[:, :, :4]
    xy = pred[:, 480:, :, :2]
    active = raw[:, 480:].abs() >= .5
    quiet = raw[:, 480:].abs() < .05
    diagnostics = dict(turn_recall=(xy[active].abs() >= .5).float().mean().item(),
                       false_turn=(xy[quiet].abs() >= .5).float().mean().item())
    if plans.size(2) == 16:
        # A single 16-tick prediction versus the same interval after three replans.
        future = raw[:, 480:].flatten(1, 2).unfold(1, 16, 4).sum(-1)
        planned = plans[:, 480:-3, :, :2].sum(-2)
        diagnostics['plan_drift'] = (planned-future).abs().mean().item()
    results = []
    for p, y, t in zip(pred, raw, target):
        # The shared scorer drops four frames. Score the exact final 30 seconds.
        result = metrics(p[None, 476:], y[None, 476:], t[None, 476:])
        if not (y[480:].abs() >= .5).any():
            result['turn_sign'] = None
        results.append(result)
    avg = {k: float(np.mean([row[k] for row in results if row[k] is not None])) for k in results[0]}
    avg.update(diagnostics)
    log(args, 'recorded', name=name, clips=len(rows), head_ms=seconds*1000/FRAMES, **avg)
    (args.out/f'{name}-real.json').write_text(json.dumps(results, allow_nan=False))
    return avg


@torch.no_grad()
def simulate(args, name, net, head, commit, sample, vision, env):
    cache = net.new_cache(env.n, torch.bfloat16)
    motion = Motion('cuda', env.n, grid=True)
    reset = torch.ones(env.n, dtype=torch.bool, device='cuda')
    rollout = Rollout(head, env.n, 'cuda', commit, sample)

    def step():
        f = motion.live(env.rgb, reset)
        p = vision(env.rgb).bfloat16()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            h = net.features(p[:, None], f, cache, reset)[0][:, 0]
            actions = rollout(h, reset)
        reset.zero_()
        return actions

    env.reset(args.sim_seed, 0)
    env.view()
    for _ in range(4):
        step()
    decide = capture(step)
    results = {}
    for mode in (0, 1):
        rows, starts = [], hashlib.sha256()
        elapsed = 0.
        for j in range(args.batches):
            env.reset(args.sim_seed+j, mode)
            if sample:
                torch.cuda.manual_seed(args.sim_seed+j+mode*10000)
            starts.update(env.observe().cpu().numpy().tobytes())
            reset.fill_(True)
            torch.cuda.synchronize()
            start = time.monotonic()
            for i in range(480):
                env.view()
                env.advance(decide())
                if (i+1) % 16 == 0 and env.stats[:, 5].bool().all().item():
                    break
            rows.append(env.stats.cpu().numpy().astype(float))
            elapsed += time.monotonic()-start
        rows = np.concatenate(rows)
        if not np.isfinite(rows).all() or not (rows[:, 0] > 0).all() or not (rows[:, 5] == 1).all():
            raise ValueError(f'invalid or incomplete simulator episodes {mode} {rows[:,5].sum()}/{len(rows)}')
        np.save(args.out/f'{name}-{mode}.npy', rows, allow_pickle=False)
        results[mode] = dict(starts=starts.hexdigest(), live_fps=rows[:, 0].sum()/4/elapsed,
                             **summary(rows))
        log(args, 'loop', name=name, mode=mode, **results[mode])
    return results


def compare(args, results):
    clips = json.loads((CACHE/'clips.json').read_bytes())
    demos = [v['demo'] for v in clips]
    base = json.loads((args.out/'A-real.json').read_text())
    for name, row in results.items():
        real = json.loads((args.out/f'{name}-real.json').read_text())
        delta = {key: bootstrap([b[key]-a[key] for a, b in zip(base, real, strict=True)], demos)
                 for key in ('drift', 'movement', 'mae')}
        for mode in (0, 1):
            if row['loop'][mode]['starts'] != results['A']['loop'][mode]['starts']:
                raise ValueError('unmatched simulator starts')
            x, y = [np.load(args.out/f'{k}-{mode}.npy') for k in ('A', name)]
            np.testing.assert_array_equal(x[:, 12:14], y[:, 12:14])
            diff = y[:, 6]-x[:, 6]
            radius = 1.96*diff.std(ddof=1)/np.sqrt(len(diff))
            delta[f'mode{mode}'] = dict(gained=int((diff > 0).sum()), lost=int((diff < 0).sum()),
                                        mean=diff.mean(), ci95=[diff.mean()-radius, diff.mean()+radius])
        row['vs_A'] = delta
    (args.out/'summary.json').write_text(json.dumps(dict(checkpoint=args.checkpoint, sha=args.sha,
        seed=args.seed, sim_seed=args.sim_seed, results=results), allow_nan=False, indent=2))


def run(args):
    path = ROOT/'runs'/args.checkpoint
    with path.open('rb') as f:
        args.sha = hashlib.file_digest(f, 'sha256').hexdigest()
    shared(args.sha)
    checkpoint = torch.load(path, weights_only=True, map_location='cpu')
    index = (ROOT/'index.json').read_bytes()
    if (checkpoint['spec']['index'] != digest(index) or checkpoint['demo_window'] != FRAMES or
            checkpoint['variant'] != 1 or checkpoint['size'] != 'small'):
        raise ValueError('incompatible base policy')
    log(args, 'start', arm=args.arm, checkpoint=args.checkpoint, sha=args.sha,
        checkpoint_step=checkpoint['steps'], seed=args.seed, sim_seed=args.sim_seed,
        batch=args.batch, steps=args.steps, lr=args.lr, lanes=args.lanes, batches=args.batches)
    net = load(path).requires_grad_(False)
    for block in net.blocks:
        block.packed_decode = True
    n = prepare(args, net, json.loads(index))
    gc.collect()
    torch.cuda.empty_cache()
    dist.barrier()
    torch.manual_seed(args.seed)
    head = make(args.arm).cuda()
    train(args, head, n)
    head.eval()
    dist.barrier()
    gc.collect()
    torch.cuda.empty_cache()
    variants = [(args.arm, head, 0, False)]
    if args.rank == 0:
        variants.append(('original', net.chunk, 0, False))
    elif args.rank == 3:
        variants.append(('D8', head, 8, False))
    else:
        # Reuse D on the two spare lanes of the secondary comparison.
        discrete = make('D')
        discrete.load_state_dict(torch.load(args.out/'D.pt', weights_only=True, map_location='cpu')['head'])
        commit = 8 if args.rank == 1 else 0
        variants.append(('D8sample' if commit else 'Dsample', discrete.cuda().eval(), commit, True))
    scores = {}
    for name, model, commit, sample in variants:
        scores[name] = dict(real=recorded(args, name, model, commit, sample))
    torch.cuda.empty_cache()
    dist.barrier()
    vision = encoder(args.vision)
    with Renderer(BUILD/'libm6render.so', ASSET, 'de_dust2', args.lanes, backend='optix') as renderer:
        env = StateArena(renderer, BUILD/'libm6sim.so', vary=True)
        env.display = Display(renderer, WORK, mesh=True)
        env.check_state(args.sim_seed)
        env.verify(args.sim_seed)
        for name, model, commit, sample in variants:
            scores[name]['loop'] = simulate(args, name, net, model, commit, sample, vision, env)
    groups = [None]*WORLD
    dist.all_gather_object(groups, scores)
    if args.rank == 0:
        compare(args, {name: score for group in groups for name, score in group.items()})
    dist.barrier()
    log(args, 'done', peak_gb=torch.cuda.max_memory_allocated()/1e9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('vision', type=Path)
    parser.add_argument('checkpoint', help='immutable policy snapshot relative to seven/runs')
    parser.add_argument('name')
    parser.add_argument('--seed', type=int, default=631)
    parser.add_argument('--sim-seed', type=int, default=955100)
    parser.add_argument('--hours', type=float, default=16.)
    parser.add_argument('--steps', type=int, default=3200)
    parser.add_argument('--batch', type=int, default=512)
    parser.add_argument('--lr', type=float, default=.0006)
    parser.add_argument('--lanes', type=int, default=32)
    parser.add_argument('--batches', type=int, default=16)
    args = parser.parse_args()
    if (not args.name.isidentifier() or '..' in Path(args.checkpoint).parts or Path(args.checkpoint).is_absolute()
            or min(args.hours, args.lr, args.batch, args.batches) <= 0 or args.steps <= 12 or args.lanes < 2):
        parser.error('invalid experiment settings')
    args.rank = int(os.environ['LOCAL_RANK'])
    args.arm = ARMS[args.rank]
    args.out = WORK/'heads'/args.name
    torch.cuda.set_device(args.rank)
    torch.cuda.set_per_process_memory_fraction(.115)
    dist.init_process_group('gloo', timeout=timedelta(minutes=30))
    try:
        if dist.get_world_size() != WORLD:
            raise ValueError('requires four ranks')
        if args.rank == 0:
            args.out.mkdir(parents=True, exist_ok=False)
        dist.barrier()
        with torch.cuda.stream(torch.cuda.Stream()):
            run(args)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
