"""Short-horizon human motion statistics for offline solo FFA training and evaluation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from .mixed import native_labels
from .rl_dm_motion import HUMAN, ROOT
from .rl_dm_routes import cell, CELLS

WINDOW = 8  # half a second, 32 native control ticks
ASSET = Path('/out/dm_style_v1.npz')
SHAPES = {'camera': (12, 100), 'strafe': (2, 60), 'look': (CELLS*8, 16)}


def describe(pos, cam, inputs, ok, stride=4):
    """Measure completed half-seconds, each confined to a single player life."""
    starts = np.lib.stride_tricks.sliding_window_view(ok, WINDOW, axis=0)
    t, lane = np.nonzero(starts[::stride].all(-1))
    t *= stride
    idx = t[:, None]+np.arange(WINDOW)
    p = pos[t[:, None]+np.arange(WINDOW+1), lane[:, None]]
    v = cam[idx, lane[:, None]].reshape(len(t), cam.shape[-2]*WINDOW, 2)
    u = inputs[idx, lane[:, None]]
    if not np.isfinite(v).all() or not np.isfinite(p).all():
        raise ValueError('invalid motion sample')
    norm = lambda x: np.linalg.norm(x, axis=-1)
    net = norm(v.sum(1))
    length = norm(v).sum(1)
    efficiency = net/length.clip(min=.001)
    peak = norm(np.diff(v, axis=1)).max(1)
    speed = norm(v).max(1)
    distance = norm(np.diff(p[..., :2], axis=1)).sum(1)
    delta = p[:, -1, :2]-p[:, 0, :2]
    angle = np.degrees(np.arctan2(delta[:, 1], delta[:, 0]))
    lateral = (u[..., 0] > 0).mean(1)
    switch = (u[:, 1:, :2] != u[:, :-1, :2]).any(-1).sum(1)
    held = u[..., 2] != 0
    active = held.any(1).astype(int)
    # Condition camera comparisons on net turn size. A required large turn
    # should be evaluated against other large turns, never against stillness.
    group = active*6+np.searchsorted([1, 4, 12, 35, 90], net)
    camera = np.ravel_multi_index((np.searchsorted([.3, .65, .9], efficiency),
                                  np.searchsorted([.15, .5, 1.5, 4], peak),
                                  np.searchsorted([.3, 1, 3, 7], speed)), (4, 5, 5))
    strafe = np.ravel_multi_index((np.searchsorted([25, 55, 85, 110], distance),
                                  np.searchsorted([0, .45, .85], lateral),
                                  np.searchsorted([0, 1], switch)), (5, 4, 3))
    # Coarse human viewing direction for a given location and travel direction.
    # This is a proxy for where people look. It uses no opponent coordinates.
    look_group = cell(p[:, 4, :2])*8+np.rint(angle/45).astype(int)%8
    look = np.rint(p[:, 4, 3]/22.5).astype(int)%16
    result = dict(t=t+WINDOW-1, lane=lane, net=net, length=length, peak=peak, speed=speed,
                distance=distance, lateral=lateral, switch=switch, active=active,
                camera=camera, group=group, strafe=strafe, look=look, look_group=look_group,
                moving=distance >= 8, travel=(norm(delta) >= 32) & (active == 0))
    if p.shape[-1] >= 5:
        result.update(pose=p[:, WINDOW//2, :5].copy(), press=held.sum(1),
                      edges=(held[:, 1:] != held[:, :-1]).sum(1))
    return result


def samples(row):
    with np.load(Path('/archive/scenes')/row['file']) as f:
        if str(f['source_sha256']) != row['sha'] or str(f['map']) != 'de_dust2':
            raise ValueError('wrong demo')
        tick, rd, ids = f['tick'], f['round'], f['steamid']
        valid = f['valid'].all(-1)
        p = f['players'].reshape(len(tick), 10, 9)[..., :5].astype('f')
    mouse, keys, _, _ = native_labels(Path('/seven/native'), row['sha'], tick, ids)
    live = valid[:-1] & valid[1:] & (ids[:-1] == ids[1:])
    live &= ((np.diff(tick) == 4) & (np.diff(rd) == 0))[:, None]
    live &= np.linalg.norm(np.diff(p[..., :2], axis=0), axis=-1) <= 32
    # The simulator logs the first native button sample per 16 Hz decision.
    k = keys[..., 0]
    u = np.stack(((k >> 9) & 3, (k >> 3) & 3, k & 1), -1)
    live &= (u[:-1, :, :2] != 3).all(-1)
    return describe(p, mouse, u, live, stride=8)


def trace(raw):
    rec = raw['records']
    live = (rec[:-1, :, 4] == 0) & (rec[:-1, :, 5] == 4)
    return describe(raw['positions'], raw['camera'], raw['signals'][..., 1:4], live)


def bins(row, key):
    if key == 'camera':
        mask, group = row['net'] >= 1, row['group']
    elif key == 'strafe':
        mask, group = row['moving'], row['active']
    else:
        mask, group = row['travel'], row['look_group']
    return mask, group[mask], row[key][mask]


def histogram(row, key):
    _, group, value = bins(row, key)
    n, m = SHAPES[key]
    return np.bincount(group*m+value, minlength=n*m).reshape(n, m)


def stats(row):
    moving, turning = row['moving'], row['net'] >= 1
    small = (row['net'] > 1) & (row['net'] <= 4)
    direct = row['net'][small]/row['length'][small] > .9
    return dict(windows=len(moving), moving=float(moving.mean()), angle_per_second=float(2*row['length'].mean()),
                direct_small_turns=float(direct.mean()) if len(direct) else None,
                small_windows=int(small.sum()),
                turns_over_35=float((row['net'] > 35).mean()),
                typical_peak=float(np.median(row['peak'][turning])),
                strafe_fraction=float(row['lateral'][moving].mean()),
                changes_per_second=float(2*row['switch'][moving].mean()))


def combine(rows):
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}


def build():
    index = {r['sha']: r for r in json.loads(Path('/seven/index.json').read_text())}
    with np.load(HUMAN) as src:
        cohorts = {split: [index[k] for k in src[split+'_sha']] for split in ('train', 'dev')}
    if ({r['series'] for r in cohorts['train']} & {r['series'] for r in cohorts['dev']}
            or any(r['split'] != split for split, rows in cohorts.items() for r in rows)):
        raise ValueError('invalid demo split')
    with ThreadPoolExecutor(5) as pool:
        for split, rows in cohorts.items():
            data = combine(list(pool.map(samples, rows)))
            info = stats(data)
            print(split, len(rows), info)
            # Scores and rewards read separate files. The training routine never opens dev.
            dest = ASSET.with_name(f'{ASSET.stem}_{split}.npz')
            tmp = dest.with_suffix('.partial.npz')
            np.savez_compressed(tmp, demos=[r['sha'] for r in rows], stats=json.dumps(info),
                                **{k: histogram(data, k) for k in SHAPES})
            tmp.replace(dest)
            del data


@lru_cache(maxsize=2)
def reference(split):
    with np.load(ASSET.with_name(f'{ASSET.stem}_{split}.npz')) as src:
        return {key: src[key].astype(float) for key in SHAPES}


def ratio(counts, human):
    """Bounded negative reverse-KL signal, centered separately within each context."""
    p = (human+.5)/(human+.5).sum(1, keepdims=True)
    q = (counts+.5)/(counts+.5).sum(1, keepdims=True)
    value = np.log(p/q).clip(-2, 2)
    center = (value*counts).sum(1, keepdims=True)/counts.sum(1, keepdims=True).clip(min=1)
    return ((value-center)*.5).clip(-1, 1)


def style(raw):
    row = trace(raw)
    train = reference('train')
    total = np.zeros_like(row['net'])
    components = []
    for key, weight in [('camera', .55), ('strafe', .3), ('look', .15)]:
        mask, group, value = bins(row, key)
        if key == 'look':
            h = train[key]
            near = h+.5*(np.roll(h, 1, axis=1)+np.roll(h, -1, axis=1))
            table = 2*near/near.max(1, keepdims=True).clip(min=1)-1
            table[h.sum(1) < 32] = 0.
        else:
            table = ratio(histogram(row, key), train[key])
        x = table[group, value]
        total[mask] += weight*x
        components.append(float(np.abs(x).sum()))
    result = np.zeros(raw['records'].shape[:2], dtype='f')
    result[row['t'], row['lane']] = total
    return result, components


def evaluation(name):
    folder = ROOT/name
    cfg = json.loads((folder/'run.json').read_text())
    rows = []
    for seed in cfg['seeds']:
        with np.load(folder/f'{seed}.npz') as raw:
            rows.append(trace(raw))
    return combine(rows)


def similarity(r, split):
    summary = stats(r)
    for key, ref in reference(split).items():
        hist = histogram(r, key)
        p = ref/ref.sum(1, keepdims=True).clip(min=1)
        q = hist/hist.sum(1, keepdims=True).clip(min=1)
        if key == 'look':
            # Score agreement only where the held-out human heading is well supported.
            w = hist.sum(1)*(ref.sum(1) >= 16)
            near = p+np.roll(p, 1, axis=1)+np.roll(p, -1, axis=1)
            summary['look_support'] = float(w.sum()/max(hist.sum(), 1))
            summary['look_agreement'] = float(w @ (near*q).sum(1)/max(w.sum(), 1))
        else:
            w = ref.sum(1)
            summary[key+'_tv'] = float((w @ (np.abs(p-q).sum(1)*.5))/max(w.sum(), 1))
    return summary


def compare(name):
    summary = similarity(evaluation(name), 'dev')
    print(name, summary)
    (ROOT/name/'style_dev.json').write_text(json.dumps(summary, allow_nan=False, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build', action='store_true')
    p.add_argument('evaluations', nargs='*')
    args = p.parse_args()
    if args.build:
        build()
    for name in args.evaluations:
        if not name.isidentifier():
            p.error('supply simple run names')
        compare(name)
