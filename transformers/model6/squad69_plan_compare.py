"""Compare G200 forecasts on each checkpoint's own verified TDM rollouts."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .squad69_plan_follow import forecasts, intervention, score
from .squad69_planner_probe import load, model, routes
from .squad67 import HORIZONS, STRIDE


def read(root, folder, tag, block, step):
    with np.load(folder / f'{tag}_plans_{block}.npz') as raw:
        z, tr = (torch.from_numpy(raw[k]) for k in ('plan', 'trace'))
        # Older RGB replays verified full actions, newer captures verify telemetry.
        n = raw['exact_records'] if 'exact_records' in raw else raw['exact_decisions']
        assert int(n) == tr[..., 0].numel() and int(raw['step']) == step
    with np.load(root / 'matches' / f'{tag}_dm_{block}.npz') as ref:
        np.testing.assert_array_equal(tr.numpy(), ref['trace'])
        np.testing.assert_array_equal(ref['start'], np.load(root / 'matches' / f'start_dm_{block}.npy'))
    features = load(folder / f'{tag}_features_{block}.pt')
    assert features.shape == (30, 960, 608) and z.shape == (6, 5, 120, 158)
    return z, tr, features


def measure(root, folder, tag, blocks, fallback):
    net, step = model(root / f'{tag}.pt')
    records = []
    for block in blocks:
        src = folder
        if fallback and not (src / f'{tag}_plans_{block}.npz').exists():
            src = fallback
        records.append(read(root, src, tag, block, step))
    z, tr, features = (torch.cat(xs) for xs in zip(*records))
    del records
    d = forecasts(z, tr)
    far = d['truth'][..., 4:, :] / z.new_tensor([450., 700., 900.])[:, None]
    choices, *_ = routes(net, z, tr[:, :, ::STRIDE, 12] > 0, far, d['ok'][..., 4:])
    result = dict(step=step, matches=len(tr), plans=z[..., 0].numel(),
                  all=score(d), quiet=score(d, True),
                  modes=choices,
                  interventions=intervention(net, z, tr, features))
    return result, d


def compare(first, second, n_draws=20000):
    """Keep all seats, respawns and overlapping forecasts in a match together."""
    worlds = len(first['ok'])
    draws = np.random.default_rng(42).integers(0, worlds, (n_draws, worlds))

    def totals(d, valid):
        error = (d['pred']-d['truth']).norm(dim=-1)
        dist = d['truth'].norm(dim=-1)
        length = d['pred'].norm(dim=-1)
        moving = valid & (dist >= 64)
        good = (d['pred']*d['truth']).sum(-1) > length * dist * 2**-.5
        ahead = d['truth'][..., 0] > dist * 2**-.5
        straight = torch.hypot(d['truth'][..., 0] - length, d['truth'][..., 1])

        def sums(x, mask=valid):
            return (x.double()*mask).sum((1, 2)).numpy()

        count = sums(valid)
        return dict(error=(sums(error), count), actual=(sums(dist), count),
                    excess_error=(sums(error-dist), count),
                    skill_vs_stay=(sums(dist-error), sums(dist)),
                    gain_over_peer=(sums(d['peer']-error), count),
                    gain_over_forward=(sums(straight-error), count),
                    closer_than_stay=(sums(error < dist), count),
                    heading_gain_over_forward=(sums(good.int()-ahead.int(), moving), sums(moving)),
                    heading45_moving=(sums(good, moving), sums(moving)))

    def estimate(num, den):
        values = num[draws].sum(1) / den[draws].sum(1)
        mean = num.sum(0)/den.sum(0)
        return mean, values

    def ci(x):
        return np.quantile(x, [.025, .975], axis=0).T

    shared = first['ok'] & second['ok']
    out = {}
    for label, masks in [('all', (first['ok'], second['ok'])),
                         ('same_seat_time_alive_both', (shared, shared))]:
        a, b = [totals(x, m) for x, m in zip((first, second), masks)]
        rows = {str(h/16): {} for h in HORIZONS}
        for key in a:
            x, dx = estimate(*a[key])
            y, dy = estimate(*b[key])
            limits = [ci(r) for r in (dx, dy, dy-dx)]
            for j, row in enumerate(rows.values()):
                row[key] = dict(first=x[j], second=y[j], delta=y[j]-x[j],
                                first_ci95=limits[0][j].tolist(), second_ci95=limits[1][j].tolist(),
                                delta_ci95=limits[2][j].tolist())
        out[label] = rows
    return out


@torch.no_grad()
def main(args):
    if len(set(args.blocks)) != len(args.blocks):
        raise ValueError('duplicate match block')
    scores, data = {}, []
    for tag in args.tags:
        scores[tag], d = measure(args.root, args.folder, tag, args.blocks, args.fallback)
        data.append(d)
        print(tag, scores[tag]['interventions'])
        for h, row in scores[tag]['all'].items():
            print(h, *[round(row[k], 3) for k in ('n', 'predicted', 'actual', 'error',
                                                  'peer_error', 'heading45_moving')])
    out = dict(tags=args.tags, blocks=args.blocks, checkpoints=scores,
               paired=compare(*data), bootstrap_draws=20000, resampling_unit='matched game')
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('folder', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--fallback', type=Path, help='optional directory for earlier captures')
    parser.add_argument('--blocks', nargs='+', type=int, choices=range(4), default=[0, 1, 2, 3])
    parser.add_argument('--tags', nargs=2, default=['bc010', 'bc025'])
    main(parser.parse_args())
