"""Probe the frozen G200 visual and planner interfaces on disjoint demo series."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .executor import relative
from .squad66 import STRIDE, boundaries, compress
from .squad69_planner_probe import decode, inputs, load, model
from .squad69_human_keys import compare, metrics as key_metrics


@torch.no_grad()
def spatial(net, data, cache):
    """Keep 12 regional vectors before projection. Verify against cached trunk output."""
    for i in range(4):
        path = cache/f'regions_{i}.pt'
        if path.exists():
            continue
        batch = load(data/f'dev_human_{i}.pt')
        ref = load(cache/f'bc025_{i}.pt')
        assert batch['source'] == ref['source']
        tiles = []
        def capture(_, args):
            tiles.append(args[0][:, ::STRIDE].clone())
        hook = net.trunk.regions.out.register_forward_pre_hook(capture)
        try:
            for j, feat in enumerate(ref['f']):
                rgb, patches, flow, fresh = (batch[k][j] for k in ('rgb','patches','motion','fresh'))
                x, _ = net.features(rgb, patches.float(), flow, fresh)
                torch.testing.assert_close(x, feat)
        finally:
            hook.remove()
        pooled = batch['patches'][:, :, ::STRIDE].float().unflatten(-2, (3, 5, 4, 5))
        torch.save(dict(tiles=torch.stack(tiles), dino=pooled.mean((-2,-4)).flatten(-3)), path)
        print('checked visual shard', i, flush=True)


def crossfit(kernels, y, series):
    """Linear ridge regression with separate intercept, nested by series.

    Compute Gram matrices once. Center and scale each source on each training
    fold, so e.g. adding twelve regional vectors doesn't swamp the 64-D plan.
    """
    pred = torch.zeros_like(y)
    fold = series % 4
    for i in range(4):
        test = fold==i
        val = fold==(i+1)%4

        def fit(train, hold, lambdas):
            gram = 0
            for k in kernels:
                # Feature mean comes from training rows alone.
                mu = k[:, train].mean(1)
                centered = k-mu[None]-mu[:, None]+mu[train].mean()
                gram = gram + centered/centered.diagonal()[train].mean().clamp_min(1e-10)
            gram = gram/len(kernels)
            kt = gram[train][:, train]
            kv = gram[hold][:, train]
            mean = y[train].mean(0)
            def solve(lam):
                a = kt.clone()
                a.diagonal().add_(lam)
                return mean + kv@torch.cholesky_solve(y[train]-mean, torch.linalg.cholesky(a))
            return torch.stack([solve(lam) for lam in lambdas])

        choices = [.01, .1, 1., 10., 100.]
        trial = fit(~(test|val), val, choices)
        err = (trial-y[val]).norm(dim=-1).mean(1)
        best = choices[int(err.argmin())]
        pred[test] = fit(~test, test, [best])[0]
    return (pred-y).norm(dim=-1)


def metrics(errors, groups, contrasts):
    row = dict(n=len(groups), errors={k:float(v.mean()) for k,v in errors.items()}, paired={})
    _, groups = torch.unique(groups, return_inverse=True)
    n = len(groups.unique())
    draws = np.random.default_rng(42).integers(0,n,(20000,n))
    count = torch.bincount(groups).numpy()[draws].sum(1)
    for x, b in contrasts:
        delta = torch.bincount(groups, weights=errors[x]-errors[b]).numpy()
        vals = delta[draws].sum(1)/count
        row['paired'][x+'-minus-'+b] = [float(delta.sum()/len(groups)),
                                        *np.quantile(vals,[.025,.975]).tolist()]
    return row


def action_input(net, features, z, lag):
    saved = []
    hook = net.body.register_forward_pre_hook(lambda module, args: saved.append(args[0]))
    try:
        net.act(features, z, torch.full_like(z[..., :1], lag/STRIDE))
    finally:
        hook.remove()
    return saved[0][..., :-64], saved[0][..., -64:]


def plan_age(net, d, ids, z, team):
    """Same lives and issuing times at every age. Use only frames available at that age."""
    times = torch.arange(0, d['f'].size(2)-STRIDE, STRIDE)
    cut = boundaries(d['live'], d['fresh'])
    pose = d['pose']
    valid = d['live'][:, :, times] & (pose[:, :, times+STRIDE+4, 7]>0)
    valid &= ~cut[:, :, times[:,None]+torch.arange(1,STRIDE+1)].any(-1)
    groups = ids[:,None,None].expand_as(valid)[valid]
    rows = {}
    for lag in (1, 4, STRIDE):
        t = times+lag
        start, end = pose[:, :, t][valid], pose[:, :, t+4][valid]
        assert ((start[:,7]>0) & (end[:,7]>0)).all()
        target = relative(start, end)[:, :2].double()
        fast, cond = action_input(net, d['f'][:,:,t][valid], z[:,:,:len(times)][valid], lag)
        signals = dict(fast=fast, cond=cond, team=team[:,:,:len(times)][valid])
        kernels = {k:x.double()@x.double().T for k,x in signals.items()}
        errors = dict(zero=target.norm(dim=-1))
        for key in ('cond','team','fast','fast_cond','fast_team'):
            errors[key] = crossfit([kernels[k] for k in key.split('_')],target,groups)
        rows[str(lag)] = metrics(errors,groups,[('cond','team'),('fast_cond','fast'),
                                               ('fast_team','fast_cond'),('cond','fast')])
        print('age',lag,len(groups),{k:round(float(v.mean()),2) for k,v in errors.items()})
    return rows


def refresh_test(net, d, ids, z):
    """Shift the phase of a 2 Hz planner, matching decisions and number of past groups.

    For actions at 8, 16, 24 the unshifted plan is eight frames old. At each
    phase the most recent group ends strictly before the action's frame.
    """
    times = torch.arange(STRIDE, d['f'].size(2), STRIDE)
    cut = boundaries(d['live'],d['fresh'])
    first = d['action'][:,:,times,0,2:4].long()
    valid = (d['ticks'][:,:,times]>0) & (first<3).all(-1)
    valid &= d['live'][:,:,times-STRIDE] & ~cut[:,:,times[:,None]-torch.arange(STRIDE)].any(-1)
    history = torch.nn.functional.pad(d['f'][...,:512], (0,0,STRIDE-1,0))
    stops = torch.nn.functional.pad(cut, (STRIDE-1,0), value=True)
    feats = d['f'][:,:,times]
    plans = {}
    for lag in (8,4,1):
        end = times-lag
        idx = end[:,None]+torch.arange(STRIDE)
        raw = compress(history[:,:,idx], stops[:,:,idx])
        plans[lag] = net.plan_group(raw,d['live'][:,:,end],stops[:,:,idx].any(-1),True)
    torch.testing.assert_close(plans[8],z[:,:,:len(times)],atol=2e-5,rtol=1e-4)

    def run(plan, lag):
        age = torch.full_like(plan[...,:1],lag/STRIDE)
        return net.act(feats,plan,age)[0][...,0,2:8]
    guesses = {f'lag_{lag}':run(plan,lag) for lag,plan in plans.items()}
    torch.testing.assert_close(guesses['lag_8'][valid],decode(net,d,z)[:,:,times,0,2:8][valid],
                               atol=2e-5,rtol=1e-4)
    guesses['no_plan'] = run(torch.zeros_like(plans[8]),0)
    guesses['old_with_young_age'] = run(plans[8],1)
    guesses['new_with_old_age'] = run(plans[1],8)
    for name,i,j in [('route',152,158),('geometry',128,158),('latent',0,128)]:
        hybrid = plans[8].clone()
        hybrid[...,i:j] = plans[1][...,i:j]
        guesses['refresh_'+name] = run(hybrid,8)
    def summarize(mask):
        records = {k:key_metrics(v[mask].unflatten(-1,(2,3)),first[mask])
                   for k,v in guesses.items()}
        return compare('lag_8',records,ids[:,None,None].expand_as(mask)[mask])
    return dict(all=summarize(valid),later=summarize(valid & (times>=16)))


@torch.no_grad()
def measure(net, cache, out):
    parts = [dict(**load(cache/f'bc025_{i}.pt'), **load(cache/f'regions_{i}.pt')) for i in range(4)]
    source = [item[0] for d in parts for item in d['source']]
    ids = torch.from_numpy(np.unique(source, return_inverse=True)[1])
    d = {k: torch.cat([item[k] for item in parts]) for k in parts[0] if k!='source'}
    raw, live, reset = inputs(d)
    embedded = net.slow.embedding(raw)
    team = net.planner(embedded, live, reset, True)
    z = net.plan_group(raw, live, reset, True)
    torch.testing.assert_close(net.project(team)[live], z[..., :128][live])
    # Conditioning depends on the plan and age alone, independent of fast features.
    features = d['f'][:, :, ::STRIDE]
    _, cond = action_input(net, features, z, 1)
    cols = dict(dino=d['dino'], tiles=d['tiles'], direct=features[...,512:],
                frame=features[...,:512], raw=raw, embedded=embedded,
                team=team, latent=z[..., :128], cond=cond)
    kernels = {}
    for key, x in cols.items():
        assert x.shape[:-1] == live.shape
        x = x[live].double()
        kernels[key] = x@x.T
    sets = {k:[k] for k in kernels}
    sets.update(raw_tiles=['raw','tiles'], raw_direct=['raw','direct'],
                raw_dino=['raw','dino'], cond_team=['cond','team'])
    series = ids[:,None,None].expand_as(live)[live]
    times = torch.arange(live.size(2))*STRIDE
    pose = d['pose']
    now = pose[:, :, times][live]
    tasks = {'location':(now[:, :2], torch.ones_like(series, dtype=torch.bool))}
    for h in (4,8,32,80,240):
        future = pose[:, :, times+h][live]
        tasks[str(h/16)] = (relative(now, future)[:, :2], future[:, 7]>0)
    report = dict(clips=len(parts[0]['source'])*len(parts), series=len(ids.unique()),
                  dimensions={k:v.size(-1) for k,v in cols.items()}, tasks={})
    for name, (y, valid) in tasks.items():
        target = y[valid].double()
        groups = series[valid]
        errors = dict(zero=target.norm(dim=-1))
        use = {k:v[valid][:,valid] for k,v in kernels.items()}
        for key, names in sets.items():
            errors[key] = crossfit([use[k] for k in names], target, groups)
        row = metrics(errors,groups,[('raw_tiles','raw'), ('raw_direct','raw'), ('raw_dino','raw'),
                                     ('team','raw'), ('latent','team'), ('cond','latent'),
                                     ('cond','team'), ('cond_team','cond')])
        print(name, row['n'], {k:round(v,1) for k,v in row['errors'].items()}, flush=True)
        report['tasks'][name] = row
    report['next_250ms_by_age_ticks'] = plan_age(net, d, ids, z, team)
    report['phase_replay'] = refresh_test(net, d, ids, z)
    out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('data', type=Path)
    parser.add_argument('cache', type=Path, help='bc025 output folder from squad69_planner_probe')
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    net, step = model(args.checkpoint)
    assert step == 11729
    spatial(net, args.data, args.cache)
    measure(net, args.cache, args.out)
