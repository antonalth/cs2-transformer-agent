"""Dust II transition support from training demos. No map data enters the actor."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from .rl_priors import GRID, SIZE, CELLS

ROUTES = Path('/out/dm_routes.npz')


def cell(xy):
    ij = np.floor(xy / SIZE).astype(np.int32) + GRID//2
    if (ij < 0).any() or (ij >= GRID).any():
        raise ValueError('position outside the Dust II grid')
    return ij[..., 0]*GRID + ij[..., 1]


def chains(cc, live):
    """Four consecutive distinct cells, with no gaps, loops or respawn jumps."""
    lane, tick = np.nonzero(((cc[:-1] != cc[1:]) & live).T)
    span = (~live).cumsum(axis=0)
    ok = (lane[2:] == lane[:-2]) & (span[tick[2:], lane[2:]] == span[tick[:-2], lane[:-2]])
    begin = cc[tick, lane].astype(np.int64)
    a, b, c = begin[:-2], begin[1:-1], begin[2:]
    d = cc[tick[2:]+1, lane[2:]]
    ok &= (a != c) & (a != d) & (b != d)
    key = ((a*CELLS + b)*CELLS + c)*CELLS + d
    return tick[2:][ok], lane[2:][ok], key[ok]


def demo_edges(row):
    with np.load(Path('/archive/scenes')/row['file'], allow_pickle=False) as data:
        if str(data['source_sha256']) != row['sha'] or str(data['map']) != 'de_dust2':
            raise ValueError('wrong recording')
        tick, rd, ids = data['tick'], data['round'], data['steamid']
        valid = data['valid'].all(-1)
        pos = data['players'].reshape(len(tick), 10, 9)[..., :2].astype(np.float32)
    continuous = (np.diff(tick) == 4) & (np.diff(rd) == 0)
    live = continuous[:, None] & valid[:-1] & valid[1:] & (ids[1:] == ids[:-1])
    before, after = pos[:-1][live], pos[1:][live]
    walking = np.linalg.norm(after-before, axis=-1) <= 32
    a, b = cell(before[walking]), cell(after[walking])
    moved = a != b
    # One vote per demo and direction, regardless of crossings or round count.
    live[live] = walking
    cc = cell(np.where(valid[..., None], pos, 0.))
    _, _, key = chains(cc, live)
    return np.unique(a[moved]*CELLS + b[moved]), int(moved.sum()), np.unique(key)


def build():
    index = json.loads(Path('/seven/index.json').read_text())
    held = {r['series'] for r in index if r['split'] != 'train'}
    demos = [r for r in index if r['split'] == 'train' and r['series'] not in held
             and r['map'] == 'de_dust2']
    np.random.default_rng(625).shuffle(demos)
    demos = demos[:128]
    if len(demos) < 16 or len({d['sha'] for d in demos}) != len(demos):
        raise ValueError('insufficient distinct training demos')
    votes = np.zeros(CELLS*CELLS, dtype=np.int16)
    total, paths = 0, []
    with ThreadPoolExecutor(5) as pool:
        for edges, n, keys in pool.map(demo_edges, demos):
            votes[edges] += 1
            total += n
            paths.append(keys)
    keys, counts = np.unique(np.concatenate(paths), return_counts=True)
    np.savez_compressed(ROUTES.with_suffix('.tmp.npz'), votes=votes.reshape(CELLS, CELLS),
                        chains=keys, counts=counts,
                        sources=[r['sha'] for r in demos], series=[r['series'] for r in demos],
                        crossings=total, grid=GRID, size=SIZE)
    ROUTES.with_suffix('.tmp.npz').replace(ROUTES)
    print(len(demos), 'training demos,', total, 'crossings,', (votes >= 3).sum(), 'supported edges')
    print(len(keys), 'distinct routes,', (counts >= 3).sum(), 'supported by three or more demos')


def load_routes():
    with np.load(ROUTES, allow_pickle=False) as data:
        if data['grid'] != GRID or data['size'] != SIZE:
            raise ValueError('route grid mismatch')
        votes = data['votes']
        # Saturate early so that less frequent paths can also earn full credit.
        return np.where(votes >= 3, np.minimum(votes/(len(data['sources'])*.25), 1.), 0.).astype('f')


def progress(pos, rec, support=None):
    """Credit each destination once per life. The action at t leads to pose t+1."""
    cc = cell(pos[..., :2])
    seen = np.zeros((cc.shape[1], CELLS), bool)
    rows = np.arange(len(seen))
    seen[rows, cc[0]] = True
    credit = np.zeros_like(cc, dtype=np.float32)
    novel = np.zeros_like(cc, dtype=bool)
    for t, (a, b) in enumerate(zip(cc[:-1], cc[1:])):
        reset = (rec[t, :, 4] > 0) | (rec[t, :, 5] < 4)
        seen[reset] = False
        novel[t] = ~reset & ~seen[rows, b]
        if support is not None:
            credit[t] = novel[t]*support[a, b]
        seen[rows, b] = True
    return credit, novel


def distinct_destinations(pos, novel):
    """Count walked destinations once across the match, excluding respawn jumps."""
    grid = cell(pos[1:, :, :2])
    return np.array([len(np.unique(g[m])) for g, m in zip(grid.T, novel[:-1].T)])


def sequences(pos, rec, novel):
    """A complete four-cell route must also end at a new destination."""
    live = (rec[:-1, :, 4] == 0) & (rec[:-1, :, 5] == 4)
    t, lane, keys = chains(cell(pos[..., :2]), live)
    with np.load(ROUTES) as src:
        paths, counts = src['chains'], src['counts']
    ix = np.searchsorted(paths, keys).clip(max=len(paths)-1)
    matches = np.where(paths[ix] == keys, counts[ix], 0)
    supported = np.zeros_like(novel, dtype=np.float32)
    supported[t, lane] = novel[t, lane]*np.where(matches >= 3, np.minimum(matches/24, 1.), 0.)
    return supported


if __name__ == '__main__':
    build()
