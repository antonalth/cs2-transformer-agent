"""Empirical Dust II movement, occupancy and stationary-view priors. Training series only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from .data import BITS
from .mixed import view_status
from .seven import ROOT, load_replay

GRID, SIZE, BANDS = 48, 192, 23
CELLS = GRID * GRID
ANGLES = 16 * 5
CLIP = 8


def samples(record):
    from demoparser2 import DemoParser

    demo, mouse, keys, status = load_replay(record, 0)
    events = dict(DemoParser(f'/archive/demos/{demo.sha}.dem').parse_events(
        ['round_freeze_end', 'bomb_planted']))
    starts = np.sort(events['round_freeze_end'].tick.unique())
    plants = np.sort(events['bomb_planted'].tick.unique()) if 'bomb_planted' in events else np.array([])
    tick = demo.tick.astype(np.int64)
    start = starts[np.searchsorted(starts, tick, side='right') - 1].astype(np.int64)
    elapsed = tick - start
    before = np.searchsorted(plants, tick, side='right') == np.searchsorted(plants, start)
    valid = demo.valid.all(-1)
    # Use the same one-keyboard-decision-per-frame representation as the actor.
    bits = ((keys[:, :, 0, None] >> np.asarray(BITS[:4], np.uint64)) & 1).astype(np.int32)
    axes = bits[..., ::2] + 2*bits[..., 1::2]
    direction = axes[..., 0] + 3*axes[..., 1]
    eligible = valid & (axes < 3).all(-1)
    ok = before & (elapsed >= 0) & (elapsed < 115*64)
    ok[1:] &= (np.diff(tick) == 4) & (start[1:] == start[:-1])
    ok[0] = False
    i, j = np.where(ok[:, None] & eligible & np.roll(eligible, 1, 0)
                    & (demo.ids == np.roll(demo.ids, 1, 0)))
    pose = demo.state[:, :90].reshape(-1, 10, 9)[i, j]
    bucket = (pose[:, 6].astype(np.int32)-2)*BANDS + elapsed[i]//320
    xy = np.floor(pose[:, :2]/SIZE).astype(np.int32) + GRID//2
    if (xy < 0).any() or (xy >= GRID).any() or (bucket < 0).any() or (bucket >= 2*BANDS).any():
        raise ValueError(f'out of range positions in {demo.sha}')
    cell = bucket*CELLS + xy[:, 0]*GRID + xy[:, 1]
    heading = np.floor((pose[:, 3]+11.25)/22.5).astype(np.int32) % 16
    pitch = np.searchsorted([-10., -3., 3., 10.], pose[:, 4])
    stationary = (direction[i, j] == 0) & (direction[i-1, j] == 0)
    facing = (cell*ANGLES + heading*5 + pitch)[stationary]
    delta = np.linalg.norm(mouse[i, j], axis=-1).mean(-1)
    speed = np.searchsorted([.08, .25, .6, 1.5], delta)
    control = (bucket*9 + direction[i, j])*5 + speed
    switch = direction[i, j] != direction[i-1, j]
    # Balanced clip replay over the round, without conditioning on a future input.
    rng = np.random.default_rng(int(demo.sha[:16], 16))
    clips = []
    for rd in np.unique(demo.round[i]):
        for n in rng.permutation(np.flatnonzero(demo.round[i] == rd))[:64]:
            t, slot = i[n], j[n]
            if t < CLIP-1:
                continue
            rows = np.arange(t-CLIP+1, t+1)
            if (not valid[rows, slot].all() or (np.diff(tick[rows]) != 4).any()
                    or (start[rows] != start[t]).any() or (demo.ids[rows] != demo.ids[t]).any()):
                continue
            clips.append((demo.pack(rows, np.full_like(rows, slot)).numpy(),
                          view_status(status, rows, slot), mouse[rows, slot], keys[rows, slot]))
            break
    return cell, facing, control, bucket[switch], clips


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demos', type=int, default=128)
    args = parser.parse_args()
    records = json.loads((ROOT/'index.json').read_bytes())
    held = {r['series'] for r in records if r['split'] != 'train'}
    train = [r for r in records if r['split']=='train' and r['series'] not in held and r['map']=='de_dust2']
    rng = np.random.default_rng(625)
    rng.shuffle(train)
    train = train[:args.demos]
    shapes = [(2*BANDS, CELLS), (2*BANDS, CELLS, ANGLES), (2*BANDS, 9, 5), (2*BANDS,)]
    tables = [np.zeros(s, np.int64) for s in shapes]
    clips = []
    with ThreadPoolExecutor(5) as pool:
        for i in range(0, len(train), 8):
            for *indices, group in pool.map(samples, train[i:i+8]):
                for table, index in zip(tables, indices, strict=True):
                    np.add.at(table.ravel(), index, 1)
                clips.extend(group)
            print('demos', min(i+8, len(train)), 'POV frames', tables[0].sum(), 'clips', len(clips))
    pos, view, controls, switches = tables
    count = pos.sum(-1)
    if not (count > 0).all() or not np.array_equal(count, controls.sum((1, 2))):
        raise ValueError('incomplete clock coverage')
    rng.shuffle(clips)
    clip = dict(zip(('scene', 'hud', 'mouse', 'buttons'), map(np.stack, zip(*clips[:2048]))))
    target = Path('/out/team_priors.npz')
    np.savez_compressed(target.with_suffix('.tmp.npz'), pos=pos, view=view, controls=controls,
                        switches=switches, sources=[r['sha'] for r in train],
                        series=[r['series'] for r in train], **clip)
    target.with_suffix('.tmp.npz').replace(target)
    print('saved', target, 'scenes', len(clip['scene']))


if __name__ == '__main__':
    main()
