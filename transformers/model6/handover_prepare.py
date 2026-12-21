"""One real, continuous Dust II 1v1 per eligible development round."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from .mixed import view_status
from .seven import ROOT, load_replay

OUT = Path('/out')
HISTORY = 128
LEAD = 4


def select(record, lead=LEAD, require_quiet=True):
    demo, mouse, buttons, status = load_replay(record, 0)
    players = demo.state[:, :90].reshape(-1, 10, 9)
    alive = players[..., 7] > 0
    teams = players[..., 6]
    duel = ((alive & (teams == 2)).sum(1) == 1) & ((alive & (teams == 3)).sum(1) == 1)
    primary = (buttons & 1).any(-1)
    onset = primary & ~np.roll(primary, 1, axis=0)
    seen, cases = set(), []
    for frame, slot in zip(*np.where(onset & duel[:, None])):
        i = frame - lead
        if i < HISTORY or not duel[i] or not alive[i, slot] or demo.round[i] in seen:
            continue
        rows = np.arange(i - HISTORY, frame + 1)
        if (
            not demo.valid[rows, slot].all()
            or not (np.diff(demo.tick[rows]) == 4).all()
            or not (demo.round[rows] == demo.round[i]).all()
            or not (demo.ids[rows] == demo.ids[i]).all()
            or not (alive[i] == alive[frame]).all()
        ):
            continue
        # Avoid ambiguous midair spawns and missing equipment metadata at the transition.
        pair = np.flatnonzero(alive[i])
        if (
            players[i, pair, 8].any()
            or (status[i, pair, 6] < 0).any()
            or (status[i, pair, 2] <= 0).any()
            or (require_quiet and primary[i:frame, slot].any())
        ):
            continue
        seen.add(demo.round[i])
        info = dict(
            sha=demo.sha,
            series=record['series'],
            round=int(demo.round[i]),
            tick=int(demo.tick[i]),
            slot=int(slot),
            other=int(pair.sum() - slot),
        )
        cases.append(
            (
                info,
                demo.pack(rows, np.full_like(rows, slot)).numpy(),
                view_status(status, rows, slot),
                status[i],
                mouse[rows, slot],
                buttons[rows, slot],
            )
        )
    return cases


def main():
    records = [
        r
        for r in json.loads((ROOT / 'index.json').read_bytes())
        if r['map'] == 'de_dust2' and r['split'] == 'dev'
    ]
    with ThreadPoolExecutor(5) as pool:
        cases = [item for group in pool.map(select, records) for item in group]
    if not cases:
        raise ValueError('no eligible duels')
    np.random.default_rng(6001).shuffle(cases)
    info, *columns = zip(*cases)
    print(len(records), 'dev demos,', len(cases), 'duels from', len({r['sha'] for r in info}), 'demos')
    np.savez(
        OUT / 'duels.npz',
        info=json.dumps(info),
        **dict(zip(('scene', 'hud', 'status', 'mouse', 'buttons'), map(np.stack, columns), strict=True))
    )


if __name__ == '__main__':
    main()
