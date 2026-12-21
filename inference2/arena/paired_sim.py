"""Resample paired solo worlds to compare scores across the same simulated starts."""
import json
from pathlib import Path
import sys

import numpy as np


def load(path):
    pack = json.loads(Path(path).read_text())
    rows = {}
    for trial in pack['results']:
        key = trial['players'], trial['delay'], trial['gain'], trial['seed']
        if key in rows:
            raise ValueError(f'duplicate {key}')
        rows[key] = np.stack([trial[k] for k in ('kills', 'deaths', 'damage')], -1)
    return pack['checkpoint'], rows


def compare(before, after):
    ref, old = load(before)
    new, current = load(after)
    if not old or old.keys() != current.keys():
        raise ValueError('incompatible paired evaluations')
    rng = np.random.default_rng(133)
    results = []
    for condition in sorted(set(k[:3] for k in old)):
        keys = sorted(k for k in old if k[:3] == condition)
        pairs = np.concatenate([np.stack([old[k], current[k]], 1) for k in keys])
        total = pairs.sum(0)
        sampled = pairs[rng.integers(len(pairs), size=(10000,len(pairs)))].sum(1)
        if not (sampled[...,1] > 0).all():
            raise ValueError('sample with zero deaths')
        kd = sampled[...,0] / sampled[...,1]
        lower, upper = np.quantile(kd[:,1]-kd[:,0], [.025, .975])
        results.append(dict(players=condition[0], ticks=condition[1], multiplier=condition[2],
                            worlds=len(pairs), totals=total.astype(int).tolist(),
                            kd=(total[:,0]/total[:,1]).round(3).tolist(),
                            kd_change_ci95=[round(lower,3), round(upper,3)]))
    return dict(order=[ref,new], columns=['kills','deaths','damage'], scores=results)


if __name__ == '__main__':
    print(json.dumps(compare(*sys.argv[1:]), indent=2))
