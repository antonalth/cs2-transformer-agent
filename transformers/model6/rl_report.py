"""Aggregate paired seeds. Resample whole series for demo handovers."""

import argparse
import json
from pathlib import Path

import numpy as np

OUT = Path('/out')
CASES = ('late', 'early', 'cold', 'native')


def summary(rows):
    a = rows.reshape(-1, rows.shape[-1])
    won = a[:, 1].astype(bool)
    return dict(
        n=len(a),
        win=int(won.sum()),
        loss=int(a[:, 2].sum()),
        unresolved=int(len(a) - won.sum() - a[:, 2].sum()),
        after250=int((won & (a[:, 0] > 16)).sum()),
        after1000=int((won & (a[:, 0] > 64)).sum()),
        win_pct=float(100 * won.mean()),
        reward=float(a[:, 3].mean()),
        primary_pct=float(100 * a[:, 5].sum() / a[:, 0].sum()),
    )


def paired(a, b, groups):
    delta = (a[:, :, 1] - b[:, :, 1]).mean(0)
    rng = np.random.default_rng(349)
    _, ix = np.unique(groups, return_inverse=True)
    total = np.bincount(ix, weights=delta)
    size = np.bincount(ix)
    draws = rng.multinomial(len(size), np.ones(len(size)) / len(size), size=6000)
    samples = (draws @ total) / (draws @ size)
    return [float(v) for v in 100 * np.array([np.mean(delta), *np.quantile(samples, [0.025, 0.975])])]


def main(name):
    with np.load('/work/handover/duels.npz') as z:
        info = json.loads(str(z['info']))
    series = [r['series'] for r in info]
    arms = []
    real = {}
    for i in range(4):
        with np.load(OUT / f'{name}-{i}.npz') as z:
            arms.append(dict(z))
        file = OUT / f'{name}-real{i}.json'
        if file.exists():
            real.update(json.loads(file.read_text()))
    assert all(arm.keys() == arms[0].keys() for arm in arms)
    data = {k: np.stack([arm[k] for arm in arms]) for k in arms[0]}
    out = dict(series=len(set(series)), demos=len({r['sha'] for r in info}), real={}, rollouts={})
    if real:
        assert len(real) == 72
        for model in real['0']:
            out['real'][model] = {
                k: float(np.mean([r[model][k] for r in real.values() if r[model][k] is not None]))
                for k in real['0'][model]
            }
    for k, v in data.items():
        case = k.split('_')[-1]
        baseline = data[f'bc_live_{case}']
        ref = data[k.rsplit('_', 2)[0] + '_live_' + case]
        scores = summary(v)
        if case == 'native':
            v, baseline, ref = [x.reshape(1, -1, x.shape[-1]) for x in (v, baseline, ref)]
            clusters = np.arange(v.shape[1])
        else:
            clusters = series
        scores['vs_bc'] = paired(v, baseline, clusters)
        scores['vs_live'] = paired(v, ref, clusters)
        out['rollouts'][k] = scores
        print(
            k,
            scores['win'],
            scores['loss'],
            scores['after250'],
            scores['after1000'],
            '%.2f' % scores['win_pct'],
            np.round(scores['vs_bc'], 2),
            np.round(scores['vs_live'], 2),
        )
    (OUT / f'{name}-summary.json').write_text(json.dumps(out, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('name')
    main(parser.parse_args().name)
