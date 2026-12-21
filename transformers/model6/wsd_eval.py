"""Score stable and cooled policies on the same recorded, unseen development POVs."""
import json

import numpy as np
import torch
import torch.distributed as dist

from .index import digest
from .plan import pack
from .plan_score import metrics
from .policy import labels
from .seven import MAPS, ROOT, lanes, schedule
from .seven_real import CACHE
from .seven_score import bootstrap
from .wsd_data import FRAMES, HZ, WORLD


@torch.no_grad()
def cache_dev(run):
    """Render the earlier seven-map control once before opening training maps."""
    data = json.loads((ROOT/'index.json').read_bytes())
    _, dev = schedule(data, run.spec.get('dev_seed', run.args.seed), 4, run.args.dev_per_map, False)
    if any(row['split'] != 'dev' or span[2] != FRAMES for row, span in dev):
        raise ValueError('expected held-out development minutes')
    jobs = lanes(dev)[run.rank]
    cached = []
    for (row, span), _ in zip(jobs, run.vision.stream(jobs, train=False), strict=True):
        if span is not None:
            cached.append((row['map'], [x.cpu() for x in run.vision.local]))
    run.log(stage='dev_ready', clips=len(dev),
            manifest=digest(json.dumps([(r['sha'], s) for r, s in dev]).encode()))
    return cached


@torch.no_grad()
def rendered(run, label, models):
    # Keep the older seven-map protocol (score after the initial 250 ms).
    local = []
    for name, buffers in run.dev:
        p, flow, actions = (v.cuda() for v in buffers)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            pred = [net(p[None], flow[None])[0].cpu() for net in models.values()]
        local.append((name, actions.cpu(), *pred))
    pieces = [None]*WORLD
    dist.all_gather_object(pieces, local)
    if run.writer:
        for name in (*MAPS, 'all'):
            samples = [v for part in pieces for v in part if name in (v[0], 'all')]
            actions = torch.stack([v[1] for v in samples])
            for col, variant in enumerate(models, start=2):
                pred = torch.stack([v[col] for v in samples])
                run.log(stage='rendered', label=label, map=name, variant=variant, clips=len(samples),
                        **metrics(pred, actions[..., :2], actions.long()))


def select(trials):
    if (len(trials) != WORLD or {t['trial'] for t in trials} != set(range(WORLD))
            or len({(t['manifest'], t['schedule']) for t in trials}) != 1
            or not all(np.isfinite(t['loss']) for t in trials)):
        raise ValueError('incomplete or incomparable sweep')
    return min(trials, key=lambda t: (t['loss'], t['trial']))


def publish(path, data):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2))
    tmp.replace(path)


@torch.no_grad()
def score(net, local, seconds, mouse, target):
    # Artificial attention resets preserve adjacent-frame motion for a fair comparison.
    p, flow, _ = local
    with torch.autocast('cuda', dtype=torch.bfloat16):
        h, _ = net.features(p.view(-1, seconds*HZ, *p.shape[1:]),
                            flow.view(-1, seconds*HZ, flow.size(-1)))
        h = h.reshape(FRAMES, -1)
        pred = net.chunk.predict(h)
        cut = FRAMES//2
        live = torch.ones_like(mouse[cut:, :, 0], dtype=torch.bool)
        loss = net.chunk.loss(h[cut:], mouse[cut:], target[cut:], live)
    # metrics drops its first four frames. All scores cover exactly the last 30s.
    result = metrics(pred[None, cut-4:], mouse[None, cut-4:], target[None, cut-4:])
    if not np.isfinite(result['turn_sign']) and not (mouse[cut:].abs() >= .5).any():
        result['turn_sign'] = None
    return dict(loss=float(loss), **result)


@torch.no_grad()
def evaluate(run, label):
    manifest = (CACHE/'clips.json').read_bytes()
    clips = json.loads(manifest)
    cases = [('stable', 60)] + [('cooled', seconds) for seconds in (1, 4, 30, 60)]
    models = dict(stable=run.trunk.net.eval(), cooled=run.branch.net.eval())
    if getattr(run, 'dev', None):
        rendered(run, label, models)
    local = {}
    for i, clip in enumerate(clips):
        if not run.sweep and i % WORLD != run.rank:
            continue
        with np.load(CACHE/clip['file']) as z:
            rgb, mouse, keys = (torch.tensor(z[k], device='cuda') for k in ('rgb', 'mouse', 'keys'))
        if len(rgb) != FRAMES:
            raise ValueError('expected one recorded minute')
        run.vision.features(rgb)
        target = pack(labels(mouse, keys))
        local[i] = [score(models[name], run.vision.local, seconds, mouse, target)
                    for name, seconds in cases]
    for net in models.values():
        net.train()
    if not run.sweep:
        pieces = [None]*WORLD
        dist.all_gather_object(pieces, local)
        local = {i: row for piece in pieces for i, row in piece.items()}
        if not run.writer:
            return

    rows = [local[i] for i in range(len(clips))]
    demos = [c['demo'] for c in clips]
    for j, (name, seconds) in enumerate(cases):
        avg = {k: float(np.mean([r[j][k] for r in rows if r[j][k] is not None])) for k in rows[0][j]}
        if seconds < 60:
            avg['intact_minus_reset'] = {
                k: bootstrap([r[-1][k]-r[j][k] for r in rows], demos)
                for k in ('loss', 'movement', 'drift')}
        run.log(stage='eval', label=label, variant=name, context=seconds,
                manifest=digest(manifest), clips=len(clips), demos=len(set(demos)), **avg)
    publish(run.root/f'{label}-real.json', dict(manifest=digest(manifest), cases=cases, metrics=rows))
    if run.sweep:
        trials = [None]*WORLD
        candidate = dict(trial=run.rank, peak=run.peak, wd=run.wd, schedule=run.spec['schedule'],
                         manifest=digest(manifest), loss=float(np.mean([r[-1]['loss'] for r in rows])))
        dist.all_gather_object(trials, candidate)
        winner = select(trials)
        if run.rank == 0:
            publish(run.root.parent/'winner.json', dict(winner=winner, trials=trials))
            run.log(stage='winner', **winner)
