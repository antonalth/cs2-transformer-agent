"""Dust II occupancy, viewing direction and short action patterns. Offline scoring only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from .rl_dm_routes import CELLS, cell
from .rl_dm_style import ASSET, HUMAN, ROOT, combine, ratio, samples, stats, trace

ZONES = CELLS*3
YAW = 32
PITCH = 7
STRIDE = 4


def where(split):
    return ASSET.with_name(f'dm_habits_v1_{split}.npz')


def measure(row):
    pos = row['pose']
    zone = 3*cell(pos[:, :2])+np.searchsorted([-50, 60], pos[:, 2])
    yaw = np.rint(pos[:, 3]*YAW/360).astype(int)%YAW
    pitch = np.searchsorted([-15, -7, -2, 2, 7, 15], pos[:, 4])
    quiet = row['active'] == 0
    hold = row['distance'] < 16
    jitter = np.maximum(0., row['length']-row['net'])
    # Categories use the same samples of the primary button and movement
    # at 16 Hz on both sources. Separate small and large rotations.
    burst = (row['press']-1)*4+np.minimum(row['edges'], 3)
    speed = np.searchsorted([25, 65, 95], row['distance'])
    group = (row['net'] > 8).astype(int)*4+speed
    return dict(zone=zone, yaw=yaw, pitch=pitch, hold=hold, quiet=quiet, jitter=jitter,
                burst=burst, group=group)


def pattern(fields):
    active = ~fields['quiet']
    codes = 32*fields['group'][active]+fields['burst'][active]
    return np.bincount(codes, minlength=256).reshape(8, 32)


def tables(row):
    m = measure(row)
    q = m['quiet']
    key = (m['zone']+ZONES*m['hold'])*YAW*PITCH+m['yaw']*PITCH+m['pitch']
    views = np.bincount(key[q], minlength=2*ZONES*YAW*PITCH).reshape(2, ZONES, YAW, PITCH)
    occupancy = np.bincount(m['zone'], minlength=ZONES)
    limits = []
    for context in range(12):
        v = m['jitter'][row['group'] == context]
        limits.append(np.quantile(v, [.5, .8]) if len(v) else [0., 1.])
    return dict(views=views, occupancy=occupancy, burst=pattern(m), excess=np.array(limits))


def build():
    index = {r['sha']: r for r in json.loads(Path('/seven/index.json').read_text())}
    with np.load(HUMAN) as src:
        cohorts = {split: [index[k] for k in src[split+'_sha']] for split in ('train', 'dev')}
    if ({r['series'] for r in cohorts['train']} & {r['series'] for r in cohorts['dev']}
            or any(r['split'] != split for split, rows in cohorts.items() for r in rows)):
        raise ValueError('invalid series split')
    with ThreadPoolExecutor(5) as pool:
        for split, demos in cohorts.items():
            row = combine(list(pool.map(samples, demos)))
            values = tables(row)
            values['demos'] = np.array([r['sha'] for r in demos])
            values['summary'] = json.dumps(stats(row))
            dest = where(split)
            temp = dest.with_suffix('.partial.npz')
            np.savez_compressed(temp, **values)
            temp.replace(dest)
            print(split, len(demos), values['summary'])
            if split == 'dev':
                print('Human development versus training', report(row, 'train'))
            del row


@lru_cache(maxsize=2)
def reference(split):
    with np.load(where(split)) as data:
        raw = data['views'].astype('f')
        out = {k: data[k].astype('f') for k in ('occupancy', 'burst', 'excess')}
    # Smooth nearby bins with wraparound on yaw only. Keep the two floors
    # of overlapping passages distinct. No use of target positions.
    possible = raw.sum((2, 3))
    yaw = raw+.75*(np.roll(raw, 1, axis=2)+np.roll(raw, -1, axis=2))
    yaw += .25*(np.roll(raw, 2, axis=2)+np.roll(raw, -2, axis=2))
    mass = yaw.copy()
    mass[..., 1:] += .5*yaw[..., :-1]
    mass[..., :-1] += .5*yaw[..., 1:]
    out.update(support=possible, mass=mass/possible[:, :, None, None].clip(min=1),
               affinity=mass/mass.max(axis=(2, 3), keepdims=True).clip(min=1))
    return out


def tv(a, b):
    return float(np.abs(a/max(1, a.sum())-b/max(1, b.sum())).sum()*.5)


def view_samples(m, ref):
    """Accumulate unsmoothed counts separately from orientation agreement."""
    hold, zone, q = m['hold'], m['zone'], m['quiet']
    for value, name in [(False, 'travel'), (True, 'hold')]:
        use = q & (hold == value)
        h = int(value)
        selected = use & (ref['support'][h, zone] >= 16)
        mass = ref['mass'][h, zone[selected], m['yaw'][selected], m['pitch'][selected]]
        yield h, name, use, selected, mass


def report(row, split='dev'):
    ref, m = reference(split), measure(row)
    hold, zone, q = m['hold'], m['zone'], m['quiet']
    result = {}
    for h, name, use, selected, mass in view_samples(m, ref):
        counts = np.bincount(zone[use], minlength=ZONES)
        result[name+'_tv'] = tv(counts, ref['support'][h])
        result[name+'_support'] = float(selected.sum()/max(use.sum(), 1))
        result[name+'_angle'] = float(mass.mean()) if len(mass) else None
        # Compare over location as well as orientation, penalizing mismatched positions.
        result[name+'_joint'] = float(mass.sum()/max(use.sum(), 1))
    small = (row['net'] > 1) & (row['net'] <= 4)
    active = ~q
    result.update(occupancy_tv=tv(np.bincount(zone, minlength=ZONES), ref['occupancy']),
                  quiet_holds=float(hold[q].mean()), active_windows=float(active.mean()),
                  primary_duty=float(row['press'].mean()/8), primary_pattern_tv=tv(pattern(m), ref['burst']),
                  median_small_excess=float(np.median(m['jitter'][small])),
                  median_active_excess=float(np.median(m['jitter'][active])),
                  median_quiet_excess=float(np.median(m['jitter'][q])))
    return result


def freshness(raw, row, novel):
    """Only give stationary credit close to a real movement or entry, never over a life boundary."""
    t, lane = row['t'], row['lane']
    rec = raw['records']
    pos = raw['positions']
    prev = np.maximum(0, t-23)
    deaths = np.vstack((np.zeros((1, rec.shape[1])), rec[:, :, 4].cumsum(0)))
    continuous = (t >= 23) & (deaths[t+1, lane] == deaths[prev, lane])
    displaced = np.linalg.norm(pos[t+1, lane, :2]-pos[prev, lane, :2], axis=-1)
    new = np.vstack((np.zeros((1, rec.shape[1])), novel.cumsum(0)))
    fresh = new[t+1, lane] != new[t+1-STRIDE, lane]
    return continuous & (displaced >= 48), fresh


def first_pause(raw, row, zone, eligible):
    """Keep the first eligible pause in a zone in each life, regardless of its quality."""
    done = raw['records'][..., 4]
    t, lane = row['t'], row['lane']
    life = done.cumsum(0, dtype=np.int64)[t, lane]*done.shape[1]+lane
    candidates = np.flatnonzero(eligible)
    key = life[candidates]*ZONES+zone[candidates]
    _, first = np.unique(key, return_index=True)
    mask = np.zeros_like(eligible)
    mask[candidates[first]] = True
    return mask


def rewards(raw, novel, stops=0.):
    """Emit independent bounded half-second terms at the decision completing each window."""
    row = trace(raw)
    m, ref = measure(row), reference('train')
    t, lane = row['t'], row['lane']
    zone, hold = m['zone'], m['hold'].astype(int)
    recent, entering = freshness(raw, row, novel)
    supported = ref['support'][hold, zone] >= 32
    affinity = ref['affinity'][hold, zone, m['yaw'], m['pitch']]
    # Look around while traveling, and reward stopping where demonstrations
    # often pause for at most 1.5 s after a move. Do not reward staying stuck.
    q = m['quiet']
    look = np.where(q & supported & ((hold == 0) | recent), affinity-.35, 0.)
    quiet_freq = ref['support'].sum(0)
    fraction = ref['support'][1]/quiet_freq.clip(min=1)
    pause = q*(hold == 1)*recent*supported*(fraction[zone]-.12).clip(-.12, .5)
    if stops:
        # A distinct reward for arriving and briefly surveying the area. A
        # static view, repeated stop or respawn cannot keep earning it.
        arrived = first_pause(raw, row, zone, q & (hold == 1) & recent & supported)
        frequency = (fraction[zone]/.30).clip(max=1.)
        pause += stops*arrived*(frequency*(.2+.8*affinity)-.12)
    occupancy = ref['occupancy'][zone]
    placement = entering*(np.log1p(occupancy)/10-.4).clip(-.3, .6)
    # The reference threshold varies with net turn size and action phase.
    # Small oscillations can be costly even far below the old six-degree limit.
    median, upper = ref['excess'][row['group']].T
    # A small constant matters at the decoder's exploration noise floor.
    # Subtract a context baseline to avoid making large turns, firing or death
    # profitable ways to escape a constant camera penalty.
    cost = np.log1p(np.maximum(m['jitter']-median, 0.)/(upper+.35))
    group = row['group']
    mean = np.bincount(group, weights=cost, minlength=12)/np.bincount(group, minlength=12).clip(min=1)
    smooth = (.65*(mean[group]-cost)).clip(-1., 1.)
    active = ~q
    buttons = np.zeros_like(look)
    table = ratio(pattern(m), ref['burst'])
    buttons[active] = table[m['group'][active], m['burst'][active]]
    parts = np.zeros((*raw['records'].shape[:2], 3), dtype='f')
    parts[t, lane] = np.stack((smooth, .6*look+.5*pause+.4*placement, buttons), -1)
    return parts


def compare(name):
    from .rl_dm_style import evaluation
    folder = ROOT/name
    result = report(evaluation(name))
    print(name, result)
    (folder/'habits_dev.json').write_text(json.dumps(result, indent=2, allow_nan=False))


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
