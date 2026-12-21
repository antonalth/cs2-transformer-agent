"""Distinguish movement information in human paths from the executor's use of it.

The oracle inputs use future demo poses only in this offline diagnostic. The
small cross-fitted classifiers never update the policy or save parameters.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .executor import relative
from .squad66 import Joint, STRIDE
from .squad67 import targets
from .squad69_planner_probe import decode, load, model, positions


def ce(logits, keys):
    return -logits.log_softmax(-1).gather(-1, keys[..., None]).squeeze(-1).sum(-1)


def compare(name, records, groups):
    """Report joint first-tick accuracy and summed per-axis cross entropy."""
    worlds, ids = torch.unique(groups, return_inverse=True)
    n = len(worlds)
    draws = np.random.default_rng(42).integers(0, n, (20000, n))
    count = torch.bincount(ids).numpy()[draws].sum(1)
    out = {}
    for arm, metrics in records.items():
        out[arm] = {}
        for key, x in metrics.items():
            diff = (x - records[name][key]).double()
            grouped = torch.bincount(ids, weights=diff).numpy()
            ci = np.quantile(grouped[draws].sum(1)/count, [.025, .975])
            out[arm][key] = dict(mean=float(x.double().mean()), delta=float(diff.mean()),
                                 delta_ci95=ci.tolist())
    return dict(n=len(groups), series=n, baseline=name, scores=out)


def metrics(scores, y):
    return dict(accuracy=(scores.argmax(-1)==y).all(-1).float(), ce=ce(scores, y))


def crossfit(x, y, groups):
    # One regularized multinomial readout per movement axis. Standardize on
    # the training series only. All clips from one series share a test fold.
    output = torch.empty(*y.shape, 3)
    for fold in range(4):
        test = groups % 4 == fold
        train = ~test
        a = x[train]
        x0 = (x-a.mean(0))/a.std(0).clamp_min(1e-5)
        x0 = F.pad(x0, (0, 1), value=1.)
        a, b = x0[train].contiguous(), y[train]
        w = torch.zeros(x0.size(-1), 6, requires_grad=True)
        opt = torch.optim.LBFGS([w], max_iter=60, line_search_fn='strong_wolfe')
        def loss():
            opt.zero_grad()
            err = ce((a@w).view(-1, 2, 3), b).mean() + .001*w[:-1].square().sum()
            err.backward()
            return err
        opt.step(loss)
        output[test] = (x0[test]@w.detach()).view(-1, 2, 3)
    return output


@torch.no_grad()
def evaluate(root, cache, tag):
    net, step = model(root / (tag+'.pt'))
    parts = [load(cache/f'{tag}_{i}.pt') for i in range(4)]
    source = [item[0] for d in parts for item in d['source']]
    ids = torch.from_numpy(np.unique(source, return_inverse=True)[1])
    d = {k: torch.cat([item[k] for item in parts]) for k in parts[0] if k!='source'}
    live = d['live']
    p, _, z = Joint.forward(net, d['f'], live, d['fresh'])
    torch.testing.assert_close(p, decode(net, d, z))
    xyz, look, far, valid = targets(d['pose'], z.size(2))
    first = d['action'][..., 0, 2:4].long()
    usable = (d['ticks'] > 0) & (first < 3).all(-1)
    usable[:, :, 0] = False
    series = ids[:, None, None].expand_as(live)
    def axes(q):
        return q[..., 0, 2:8].unflatten(-1, (2, 3))

    def direct(q):
        stats = metrics(axes(q)[usable], first[usable])
        labels = d['action'][..., 2:4].long()[usable]
        allowed = labels < 3
        lp = q[..., 2:8].unflatten(-1, (2, 3))[usable].log_softmax(-1)
        val = -lp.gather(-1, labels.clamp_max(2)[..., None]).squeeze(-1)
        stats['four_tick_ce'] = (val*allowed).sum((1,2))/allowed.sum((1,2))*2
        return stats

    arms = dict(intact=direct(p))
    for name, a, b in [('no_route',152,158), ('no_near',128,152), ('no_geometry',128,158),
                       ('no_latent',0,128)]:
        alt = z.clone()
        alt[..., a:b] = 0.
        arms[name] = direct(decode(net, d, alt))
    without_plan = net.act(d['f'], torch.zeros_like(d['f'][...,:158]),
                           torch.zeros_like(d['f'][...,:1]))[0]
    arms['no_plan'] = direct(without_plan)
    # Replace only available targets, preserving the original age and latency.
    for name in ('true_near_xy', 'true_far_xy', 'true_all'):
        alt = z.clone()
        near = alt[...,128:152].unflatten(-1, (4, 6))
        route = alt[...,152:].unflatten(-1, (3, 2))
        if name != 'true_far_xy':
            n = 2 if name=='true_near_xy' else 6
            near[..., :n] = torch.where(valid[..., :4, None],
                                         torch.cat([xyz, look], -1)[..., :n], near[..., :n])
        if name != 'true_near_xy':
            route.copy_(torch.where(valid[..., 4:, None], far, route))
        arms[name] = direct(decode(net, d, alt))
    report = dict(tag=tag, step=step, frozen=compare('intact', arms, series[usable]))
    if tag != 'bc025':
        return report

    # Match the eligible decisions across all horizons, including 15 seconds.
    t = torch.arange(live.size(2))
    plan = ((t-1)//STRIDE).clamp_min(0)
    use = usable & valid[:, :, plan].all(-1) & (t>=4)
    pose = d['pose']
    current = pose[:, :, t][use]
    tick = t.expand_as(use)[use]
    age = ((tick-1)%STRIDE + 1).float()/STRIDE
    chosen = plan.expand_as(use)[use]
    assert torch.equal(tick, chosen*STRIDE + (age*STRIDE).long())
    base = torch.cat([axes(p)[use].flatten(1), age[:, None]], 1)
    y = first[use]
    pred = positions(z)[0][:, :, plan][use]
    def local(dt):
        return relative(current, pose[:, :, (t+dt).clamp_min(0)][use])[..., :2]
    def issued(dt):
        return relative(pose[:, :, plan*STRIDE][use],
                        pose[:, :, plan*STRIDE+dt][use])[..., :2]
    # Give the diagnostic exact odometry since the plan was made. This uses
    # simulator/demo pose information unavailable to the vision-only actor.
    anchor = pose[:, :, plan*STRIDE][use]
    progress = relative(anchor, current)[..., :2]
    theta = (current[:, 3]-anchor[:, 3]).deg2rad()
    def recenter(goal):
        x, y = (goal-progress).unbind(1)
        c, s = theta.cos(), theta.sin()
        return torch.stack([x*c-y*s, x*s+y*c], 1)
    torch.testing.assert_close(recenter(issued(8)),
        relative(current, pose[:, :, plan*STRIDE+8][use])[..., :2], atol=1e-3, rtol=1e-5)
    def interpolate(half, one):
        # Piecewise linear displacement at now + 250 ms, using the last plan.
        u = age[:, None] + .5
        return half*u.clamp_max(1.) + (one-half)*(u-1.).clamp_min(0.)
    odometry = torch.cat([recenter(torch.zeros_like(progress)), theta.cos()[:, None],
                          theta.sin()[:, None]], 1)
    def with_goal(goal):
        return torch.cat([odometry, recenter(goal)], 1)
    features = dict(calibrated=None, predicted_near=pred[:,:4].flatten(1),
                    predicted_far=pred[:,4:].flatten(1),
                    odometry=odometry,
                    predicted_250_recenter=with_goal(interpolate(pred[:,0], pred[:,1])),
                    true_250_recenter=with_goal(interpolate(issued(8), issued(16))),
                    true_250_odometry=torch.cat([odometry, local(4)], 1),
                    true_issued_near=torch.cat([issued(h) for h in (8,16,24,32)], 1),
                    true_issued_far=torch.cat([issued(h) for h in (80,160,240)], 1),
                    true_issued_half=issued(8), true_issued_2s=issued(32),
                    true_issued_15s=issued(240), prior_250ms=local(-4),
                    true_current_250ms=local(4), true_current_500ms=local(8),
                    true_current_2s=local(32), true_current_15s=local(240))
    for key, inputs in [('probe', base), ('probe_without_plan',
                        torch.cat([axes(without_plan)[use].flatten(1), age[:, None]], 1))]:
        rows = {}
        for name, extra in features.items():
            x = inputs if extra is None else torch.cat([inputs, extra, extra.abs()], 1)
            with torch.enable_grad():
                guess = crossfit(x, y, series[use])
            rows[name] = metrics(guess, y)
        report[key] = compare('calibrated', rows, series[use])
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('cache', type=Path, help='planner_probe feature shards for both checkpoints')
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    results = [evaluate(args.root, args.cache, tag) for tag in ('bc010', 'bc025')]
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False)+'\n')
