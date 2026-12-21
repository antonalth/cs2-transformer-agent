"""Reward matched human motion during travel, separately from contacts."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from .mixed import native_labels
from .rl_dm_routes import ROUTES, progress, sequences

ROOT = Path('/out/persistent')
HUMAN = Path('/out/dm_motion.npz')
# Path length in one second, straightness, heading alignment and absolute turn.
BINS = ([16, 64, 112, 160, 200, 230, 260], [.6, .9, .98], [-.3, .35, .9], [10, 35, 90])
SHAPE = tuple(len(b)+1 for b in BINS)


def totals(x, steps=16):
    s = np.cumsum(x, axis=0, dtype=np.float64)
    return s[steps-1:] - np.concatenate((np.zeros_like(s[:1]), s[:-steps]))


def features(pos):
    d = np.diff(pos[..., :2], axis=0)
    heading = np.deg2rad(pos[:-1, ..., 3])
    fwd = np.stack((np.cos(heading), np.sin(heading)), -1)
    turn = np.abs((np.diff(pos[..., 3], axis=0)+180)%360-180)
    path = totals(np.linalg.norm(d, axis=-1))
    net = np.linalg.norm(pos[16:, ..., :2]-pos[:-16, ..., :2], axis=-1)
    alignment = totals((d*fwd).sum(-1))/np.maximum(path, 1)
    return np.stack((path, net/np.maximum(path, 1), alignment, totals(turn)), -1)


def buckets(f):
    code = [np.searchsorted(b, f[..., i]) for i, b in enumerate(BINS)]
    return np.ravel_multi_index(tuple(code), SHAPE)


def histogram(f):
    return np.bincount(buckets(f), minlength=np.prod(SHAPE))


def human_sample(row):
    with np.load(Path('/archive/scenes')/row['file'], allow_pickle=False) as data:
        if str(data['source_sha256']) != row['sha'] or str(data['map']) != 'de_dust2':
            raise ValueError('bad demo id')
        tick, rd, ids = data['tick'], data['round'], data['steamid']
        valid = data['valid'].all(-1)
        pose = data['players'].reshape(len(tick), 10, 9)[..., :4].astype(np.float32)
    mouse, keys, _, _ = native_labels(Path('/seven/native'), row['sha'], tick, ids)
    ok = valid[:-1] & valid[1:] & (ids[:-1] == ids[1:])
    ok &= ((np.diff(tick) == 4) & (np.diff(rd) == 0))[:, None]
    ok &= np.linalg.norm(np.diff(pose[..., :2], axis=0), axis=-1) <= 32
    # Match observable game input in both populations. Do not select by future score.
    quiet = ((keys[:-1] & 1) == 0).all(-1)
    use = totals(ok & quiet) == 16
    f = features(pose)[::16][use[::16]]
    # Contiguous native 64 Hz deltas, no round or death boundary.
    rng = np.random.default_rng(int(row['sha'][:16], 16))
    t, j = np.nonzero(totals(ok) == 16)
    subset = rng.choice(len(t), min(256, len(t)), replace=False)
    m = mouse[t[subset, None]+np.arange(16), j[subset, None]]
    return f.astype('f'), m.reshape(-1, 64, 2).astype('f')


def build():
    index = json.loads(Path('/seven/index.json').read_text())
    with np.load(ROUTES) as source:
        ids = set(source['sources'])
        series = set(source['series'])
    train = [r for r in index if r['sha'] in ids]
    dev = [r for r in index if r['split'] == 'dev' and r['series'] not in series and r['map'] == 'de_dust2']
    if not dev:
        raise ValueError('missing development series')
    rows = {}
    with ThreadPoolExecutor(4) as pool:
        for split, demos in [('train', train), ('dev', dev[:32])]:
            motion, mouse = zip(*pool.map(human_sample, demos))
            f, v = np.concatenate(motion), np.concatenate(mouse)
            if not np.isfinite(f).all() or not np.isfinite(v).all():
                raise ValueError('nonfinite human trajectory')
            rows[split] = histogram(f)
            rows[split+'_sha'] = np.asarray([r['sha'] for r in demos])
            rows[split+'_mouse'] = v
            moving = f[:, 0] > 16
            print(split, len(demos), 'demos', len(f), 'windows, moving', round(moving.mean(), 3),
                  'median while moving', np.median(f[moving], axis=0))
    np.savez_compressed(HUMAN.with_suffix('.tmp.npz'), **rows)
    HUMAN.with_suffix('.tmp.npz').replace(HUMAN)


def windows(pos, rec, flags):
    valid = totals((rec[:-1, :, 4] == 0) & (rec[:-1, :, 5] == 4) & (flags[:-1] == 0)) == 16
    return features(pos), valid


def distribution(hist):
    # Compare moving windows only. Standing still is common during human rounds.
    n = hist.copy().reshape(SHAPE)
    n[0] = 0
    return n.ravel()/max(n.sum(), 1)


def style_table(simulated):
    with np.load(HUMAN) as src:
        p = distribution(src['train'])
    q = distribution(simulated)
    # Bounded density-ratio reward, positive for underrepresented human movements.
    return ((p-q)/(p+q+.0001)).astype('f')


def rewards(pos, rec, flags, table, support, paths=0., edges=1.):
    credit, novel = progress(pos, rec, support)
    routes = edges*credit
    if paths:
        routes += paths*sequences(pos, rec, novel)
    f, valid = windows(pos, rec, flags)
    moving = f[..., 0] > 16
    # Withhold the navigation bonus during engagements. Score the preceding
    # one-second interval at completion, so it cannot survive a respawn.
    quiet = totals((rec[:-1, :, :3] != 0).any(-1)) == 0
    style = np.zeros_like(routes)
    style[15:-1] = valid*quiet*np.where(moving, table[buckets(f)], -.5)
    return routes, style


if __name__ == '__main__':
    build()
