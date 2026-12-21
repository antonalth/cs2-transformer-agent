"""Build training-only Dust II starts and short aligned BC clips from complete rounds."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from .mixed import view_status
from .seven import ROOT, load_replay

LENGTH = 8


def select(record):
    from demoparser2 import DemoParser

    demo, mouse, buttons, status = load_replay(record, 0)
    rng = np.random.default_rng(int(demo.sha[:16], 16))
    # The scene format lacks objective state. Only branch before its transition.
    parser = DemoParser(f'/archive/demos/{demo.sha}.dem')
    events = dict(parser.parse_events(['round_freeze_end', 'bomb_planted']))
    starts = np.sort(events['round_freeze_end'].tick.unique())
    plants = np.sort(events['bomb_planted'].tick.unique()) if 'bomb_planted' in events else np.array([])
    tick = demo.tick.astype(np.int64)
    start = starts[np.searchsorted(starts, tick, side='right') - 1].astype(np.int64)
    remaining = 115 * 64 - (tick - start)
    before = np.searchsorted(plants, tick, side='right') == np.searchsorted(plants, start)
    players = demo.state[:, :90].reshape(-1, 10, 9)
    alive = players[..., 7] > 0
    teams = players[..., 6]
    good = (status[..., 0] >= 0) & (status[..., 1] >= 0) & (status[..., 2] > 0)
    items = status[..., 6]
    good &= (items > 0) & (items <= 36) & ~np.isin(items, [7, 17])
    good &= (status[..., 7] == 0) & (status[..., 9] < 0)
    eligible = before & (remaining >= 10 * 64) & (remaining <= 30 * 64)
    eligible &= (good | ~alive).all(1) & (teams == 2).any(1) & (teams == 3).any(1)
    # Sample round-start equipment from early live observations on each side.
    early = (remaining >= 108 * 64) & (remaining <= 114 * 64)
    gear = []
    for side in (2, 3):
        ii, jj = np.where(early[:, None] & good & (teams == side))
        if not len(ii):
            return [], None
        sel = rng.choice(len(ii), 512)
        gear.append(status[ii[sel], jj[sel]][:, [0, 1, 6]])
    cases = []
    for rd in np.unique(demo.round[eligible]):
        for i in rng.permutation(np.flatnonzero(eligible & (demo.round == rd))):
            if i < LENGTH - 1:
                continue
            rows = np.arange(i + 1 - LENGTH, i + 1)
            if (np.diff(tick[rows]) != 4).any() or (demo.round[rows] != rd).any() or (
                demo.ids[rows] != demo.ids[i]
            ).any():
                continue
            slots = np.flatnonzero(demo.valid[rows].all((0, 2)) & alive[i])
            if not len(slots):
                continue
            slot = int(rng.choice(slots))
            info = dict(sha=demo.sha, series=record['series'], tick=int(tick[i]), round=int(rd), slot=slot)
            cases.append((info, demo.pack(rows, np.full_like(rows, slot)).numpy(),
                          view_status(status, rows, slot), status[i], remaining[i],
                          mouse[rows, slot], buttons[rows, slot]))
            break
    return cases, np.stack(gear)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--count', type=int, default=1024)
    args = p.parse_args()
    records = json.loads((ROOT / 'index.json').read_bytes())
    held = {r['series'] for r in records if r['split'] != 'train'}
    records = [r for r in records if r['map'] == 'de_dust2' and r['split'] == 'train'
               and r['series'] not in held]
    rng = np.random.default_rng(625)
    rng.shuffle(records)
    cases, gear, sources = [], [], []
    with ThreadPoolExecutor(5) as pool:
        for i in range(0, len(records), 10):
            group = records[i:i+10]
            for r, (examples, items) in zip(group, pool.map(select, group)):
                if items is not None:
                    cases.extend(examples)
                    gear.append(items)
                    sources.append(r['sha'])
            print('demos', len(sources), 'eligible rounds', len(cases))
            if len(cases) >= args.count:
                break
    if len(cases) < args.count:
        raise ValueError(f'only {len(cases)} eligible rounds')
    rng.shuffle(cases)
    info, *cols = zip(*cases[:args.count])
    path = Path('/out/rounds.npz')
    arrays = dict(zip(('scene', 'hud', 'status', 'remaining', 'mouse', 'buttons'), map(np.stack, cols)))
    np.savez(path.with_suffix('.tmp.npz'), info=json.dumps(info), sources=sources,
             gear=np.concatenate(gear, axis=1), **arrays)
    path.with_suffix('.tmp.npz').replace(path)
    print(path, len(info), 'rounds', len({r['sha'] for r in info}), 'demos')


if __name__ == '__main__':
    main()
