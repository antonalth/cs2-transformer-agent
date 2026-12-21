"""Combine validated direct matches with paired held-out simulator starts."""
import json
from pathlib import Path
import re
import sys

import numpy as np


def simulated(data, expected=4):
    rows = {}
    for r in data['results']:
        if (r['worlds'], r['seconds'], r['profile']) != (24,30,'both') or r['seed'] in rows:
            raise ValueError('incompatible simulation or repeated seed')
        rows[r['seed']] = np.stack([r[k] for k in ('kills','deaths','damage')], axis=1)
    if len(rows)!=expected or any(row.shape!=(24,3) for row in rows.values()):
        raise ValueError(f'expected {expected} sets of 24 worlds')
    return rows


def compare(reference, current):
    if current.keys()!=reference.keys():
        raise ValueError('unpaired simulation starts')
    pairs = np.concatenate([np.stack((reference[k],current[k]),1) for k in sorted(reference)])
    sample = np.random.default_rng(134).integers(len(pairs),size=(10000,len(pairs)))
    sums = pairs[sample].sum(1)
    ratios = sums[...,0]/sums[...,1]
    delta = np.diff(ratios,axis=1).ravel()
    k,d,damage = pairs[:,1].sum(0).astype(int).tolist()
    return dict(worlds=len(pairs), kills=k, deaths=d, damage=damage, kd=round(k/d,3),
                paired_kd_delta_ci95=np.quantile(delta,[.025,.975]).round(3).tolist())


def summarize(root, labels, expected=4):
    out = {}
    by_checkpoint = {}
    for label in labels:
        run = root/'results'/label
        score = json.loads((run/'result.json').read_text())
        path = root/'media'/f'{label}.json'
        if path.exists():
            sim = json.loads(path.read_text())
            by_checkpoint[score['checkpoint']] = sim
        else:
            sim = by_checkpoint[score['checkpoint']]
        if score['checkpoint']!=sim['checkpoint'] or score['client']!='player':
            raise ValueError('mismatched checkpoint or camera')
        policy = (run/'policy.log').read_text()
        if 'CUDA graph action parity passed' not in policy or 'Camera gain, lens gain, adjusted decisions 1.0 1.0 0' not in policy:
            raise ValueError('unexpected client settings')
        rows = simulated(sim, expected)
        if not out:
            reference = rows
        times = re.findall(r'inference p50/p95 ([\d.]+)/([\d.]+) ms',policy)
        score['timing']['inference_p50_p95_ms'] = list(map(float,times[-1]))
        score['sim'] = compare(reference,rows)
        score['sim'].update({k:sum(r[k] for r in sim['results'])
                             for k in ('scoped','secondary','on_scopable')})
        out[label] = score
    return out


def delay_test(root):
    results = {}
    for label in ('base','reduced','slow','slow_reduced'):
        data = json.loads((root/'media'/f'seat_{label}.json').read_text())
        if data['checkpoint']!='dm125_finish/55':
            raise ValueError('timing test used different weights')
        rows = simulated(data)
        if label=='base':
            reference = rows
        result = compare(reference, rows)
        result.update(gain=data['results'][0].get('gain',1.),
                      delay_ticks=np.mean([r['delay_ticks'] for r in data['results']]).round(3))
        results[label] = result
    return results


if __name__ == '__main__':
    root = Path(sys.argv[1])
    print(json.dumps(dict(matches=summarize(root,sys.argv[2:]),delay_test=delay_test(root)),
                     indent=2, allow_nan=False))
