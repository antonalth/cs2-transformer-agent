"""Paired BC retention over a joint PPO trajectory on held-out one-minute POVs."""
import argparse
import copy
import csv
import hashlib
from itertools import groupby
import json
from pathlib import Path

import numpy as np
import torch

from .motion import Motion
from .plan import pack
from .policy import labels
from .round_policy import checkpoint_path
from .seven import ROOT, WORK, Display, Renderer, lanes, prefetch, schedule, split_status
from .seven_real import CACHE
from .team_policy import Network

LOGS = Path('/out/persistent')
FRAMES = 960
CUT = 480


def samples():
    rows = json.loads((ROOT/'index.json').read_bytes())
    _, dev = schedule(rows, 57119, 4, 12, False)
    real = json.loads((CACHE/'clips.json').read_bytes())
    train = {g for r in rows if r['split'] == 'train' for g in r['groups']}
    groups = json.loads((WORK/'splits.json').read_bytes())
    if (len(dev) != 84 or len({r['sha'] for r, _ in dev}) != len(dev)
            or any(r['split'] != 'dev' or train.intersection(r['groups']) or s[2] != FRAMES for r, s in dev)
            or len(real) != 72 or len({r['file'] for r in real}) != len(real)
            or any(groups['split'][r['demo']] != 'dev' or groups['groups'][r['demo']] in train for r in real)):
        raise ValueError('invalid development manifest or overlap with training')
    return dev, real


def continuation(start, end):
    """Follow one trained branch back to a known parent, excluding sibling experiments."""
    cursor, stages, seen = end, [], set()
    while cursor != start:
        name, step = cursor.split('/')
        if not name.isidentifier() or not step.isdigit() or cursor in seen:
            raise ValueError('invalid continuation')
        seen.add(cursor)
        run = LOGS/name
        meta = json.loads((run/'run.json').read_text())
        logs = [json.loads(line) for line in (run/'train.jsonl').read_text().splitlines()[:int(step)]]
        if (not meta['joint'] or not logs or [r['step'] for r in logs] != list(range(1, int(step)+1))
                or not meta['resume_optimizer']):
            raise ValueError('incomplete continuation')
        stages.append((name, logs))
        cursor = meta['checkpoint']
    points = {0: start}
    keep = {0}
    for name, logs in reversed(stages):
        base = max(points)
        for r in logs:
            points[base+r['decisions']] = f"{name}/{r['step']}"
        keep.add(max(points))
    for t in range(1_000_000, max(points), 1_000_000):
        keep.add(min(points, key=lambda x: abs(x-t)))
    return {n: points[n] for n in sorted(keep)}


def milestones(prefix, end=None):
    completed = (LOGS/(prefix+'_long')/'results.tsv').read_text().splitlines()
    if end:
        return continuation(completed[-1].split()[1], end)
    points = {}
    base = 0
    for line in completed:
        n, ck, _, _ = line.split()
        name, last = ck.split('/')
        run = LOGS/name
        config = json.loads((run/'run.json').read_bytes())
        if not base:
            points[0] = config['checkpoint']
        elif config['checkpoint'] != points[base]:
            raise ValueError('broken checkpoint chain')
        for raw in (run/'train.jsonl').read_text().splitlines():
            row = json.loads(raw)
            points[base+row['decisions']] = f"{name}/{row['step']}"
        base = int(n)
        if points[base] != ck or max(points) != base:
            raise ValueError('incomplete training stage')
    targets = [0, 192000, *range(1_000_000, base+100_000, 1_000_000)]
    return {n: points[n] for n in sorted({min(points, key=lambda x: abs(x-t)) for t in targets})}


def data(rank):
    dev, real = samples()
    jobs = lanes(dev)[rank]
    batches = prefetch(jobs, 0)
    for name, group in groupby(zip(jobs, batches, strict=True), key=lambda v: v[0][0]['map']):
        asset = Path('/assets/de_dust2.cs2map') if name == 'de_dust2' else ROOT/'maps'/name/f'{name}.cs2map'
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        with Renderer(WORK/'build/viewmodel/libm6render.so', asset, name, 64, backend='optix') as render:
            display = Display(render, WORK, mesh=True)
            for (record, span), (source, sample) in group:
                if source != name:
                    raise ValueError('map mismatch')
                states, status, truth = (v.cuda() for v in sample)
                frames = []
                for s, m in zip(states.split(64), status.split(64), strict=True):
                    hud, items = split_status(m)
                    frames.append(display(render(s, sequence=len(s), items=items), extra=hud))
                yield dict(source='rendered', map=name, demo=record['sha'], span=span), torch.cat(frames), truth
    for row in real[rank::4]:
        with np.load(CACHE/row['file']) as z:
            rgb, mouse, keys = (torch.tensor(z[k], device='cuda') for k in ('rgb', 'mouse', 'keys'))
        truth = torch.cat((mouse, pack(labels(mouse, keys))[..., 2:]), -1)
        yield dict(source='recorded', map=row['map'], demo=row['demo'], span=row['file']), rgb, truth


def encode(net, motion, rgb):
    patches, flows = [], []
    for i in range(0, FRAMES, 64):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            patches.append(net.patches(rgb[i:i+64]))
        # Keep motion continuous across DINO minibatches, reset at each POV.
        flows.append(motion.clip(rgb[max(0, i-1):i+64])[int(i > 0):])
    return torch.cat(patches)[None], torch.cat(flows)[None]


def score(policy, patches, flow, truth):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        h = policy.observe(patches, None, None, motion=flow)[0, CUT:].float()
    # Match the FP32 action loss used by joint PPO, independent of the DM controller.
    y = truth[CUT:]
    live = torch.ones_like(y[..., 0], dtype=torch.bool)
    loss = policy.chunk.loss(h, y[..., :2], y.long(), live)
    pred = policy.chunk.predict(h)
    drift = (pred[..., :2]-y[..., :2]).flatten(0, 1).unfold(0, 16, 4).sum(-1).abs().mean()
    ok = (y[..., 2:4] < 3).all(-1)
    movement = ((pred[..., 2:4] == y[..., 2:4]).all(-1) & ok).sum()/ok.sum().clamp_min(1)
    return torch.stack((loss, drift, movement))


@torch.no_grad()
def evaluate(prefix, dest, rank, end=None):
    points = milestones(prefix, end)
    net = Network(points[0]).requires_grad_(False)
    vision = net.encoder.state_dict()
    vision = {k: v.cpu() for k, v in vision.items()}
    models = [net.net]
    for name in list(points.values())[1:]:
        ck = torch.load(checkpoint_path(name), map_location='cpu', mmap=True, weights_only=True)
        if any(not torch.equal(ck['vision'][k], v) for k, v in vision.items()):
            raise ValueError('cannot share a changed encoder')
        model = copy.deepcopy(net.net)
        model.load_state_dict(ck['policy'])
        models.append(model)
    motion = Motion('cuda', grid=True)
    records = []
    for meta, rgb, truth in data(rank):
        if len(rgb) != FRAMES or truth.shape != (FRAMES, 4, 11) or not torch.isfinite(truth).all():
            raise ValueError('invalid POV')
        p, flow = encode(net, motion, rgb)
        values = torch.stack([score(m, p, flow, truth) for m in models]).cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError('nonfinite scores')
        records.append(dict(**meta, values=values.tolist()))
        print(rank, len(records), meta['source'], meta['map'], values[[0, -1], 0].tolist())
    packet = dict(points=list(points.items()), records=records)
    (dest/f'{rank}.json').write_text(json.dumps(packet, allow_nan=False))


def report(prefix, dest, end=None):
    points = milestones(prefix, end)
    records = []
    for rank in range(4):
        packet = json.loads((dest/f'{rank}.json').read_bytes())
        if dict(packet['points']) != points:
            raise ValueError('different models across shards')
        records.extend(packet['records'])
    dev, real = samples()
    items = sorted((r['source'], r['map'], r['demo'], str(r['span'])) for r in records)
    expected = [('rendered', r['map'], r['sha'], str(s)) for r, s in dev]
    expected += [('recorded', r['map'], r['demo'], r['file']) for r in real]
    if items != sorted(expected):
        raise ValueError('missing or duplicated samples')
    rows = []
    for source in ('rendered', 'recorded'):
        group = [r for r in records if r['source'] == source]
        for name in ['all', *sorted({r['map'] for r in group})]:
            cohort = [r for r in group if name == 'all' or r['map'] == name]
            values = np.array([r['values'] for r in cohort])
            ids, inverse = np.unique([r['demo'] for r in cohort], return_inverse=True)
            # Resample whole matches, preserving the paired checkpoints within a POV.
            sample = np.random.default_rng(907).multinomial(len(ids), [1/len(ids)]*len(ids), size=5000)
            weights = sample[:, inverse].astype(float)
            weights /= weights.sum(1, keepdims=True)
            change = values[:, :, 0]-values[:, :1, 0]
            ci = np.quantile(weights @ change, [.025, .975], axis=0)
            for i, (n, ck) in enumerate(points.items()):
                loss, drift, movement = values[:, i].mean(0)
                rows.append(dict(source=source, map=name, clips=len(cohort), demos=len(ids), decisions=n,
                                 checkpoint=ck, loss=loss, delta=change[:, i].mean(), low=ci[0, i],
                                 high=ci[1, i], drift=drift, movement=movement))
            if name in ('all', 'de_dust2'):
                print(rows[-1])
    with (dest/'loss.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(manifest=hashlib.sha256(json.dumps(items).encode()).hexdigest(), rows=rows)
    (dest/'loss.json').write_text(json.dumps(summary, allow_nan=False, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('prefix')
    p.add_argument('name')
    p.add_argument('--rank', type=int, choices=range(4))
    p.add_argument('--report', action='store_true')
    p.add_argument('--end', help='follow a continuation from the completed prefix to this checkpoint')
    a = p.parse_args()
    if not a.prefix.isidentifier() or not a.name.isidentifier() or (a.rank is None) != a.report:
        p.error('supply simple identifiers and either a rank or --report')
    out = LOGS/a.name
    out.mkdir(exist_ok=True)
    if a.report:
        report(a.prefix, out, a.end)
    else:
        with torch.cuda.stream(torch.cuda.Stream()):
            evaluate(a.prefix, out, a.rank, a.end)
