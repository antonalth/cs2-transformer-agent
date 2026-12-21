"""Count replay-time audio sources in a balanced sample of the scoped training split."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from demoparser2 import DemoParser
import numpy as np

from model7_audio_audit import GUN_IDS, OTHER_GUNS


ROOT = Path('/seven/scoped-v5')


def count(row):
    parser = DemoParser('/archive/demos/' + row['sha'] + '.dem')
    with np.load(ROOT / 'scenes' / row['file']) as scene:
        tick = scene['tick'].astype('int64')
    # One observation followed by four action ticks per replay decision.
    active = np.zeros(tick.max() + 5, dtype=bool)
    for offset in range(1, 5):
        active[tick + offset] = True

    def select(frame):
        t = frame.tick.to_numpy()
        return frame[(t >= 0) & (t < len(active)) & active[np.clip(t, 0, len(active)-1)]]

    ev = dict(parser.parse_events(['weapon_fire', 'player_sound']))
    weapons = select(ev['weapon_fire']).weapon.str.removeprefix('weapon_')
    steps = ev.get('player_sound')
    fields = () if steps is None else tuple(sorted(steps.columns))
    return Counter(weapons), 0 if steps is None else int(select(steps).step.sum()), fields


def main():
    rows = json.loads((ROOT / 'index.json').read_bytes())
    counts = Counter()
    chosen = []
    for row in sorted(rows, key=lambda x: x['sha']):
        if row['split'] == 'train' and counts[row['map']] < 10:
            chosen.append(row)
            counts[row['map']] += 1
    print('sample', counts)
    shots, fields, coverage = Counter(), Counter(), Counter()
    steps = 0
    with ProcessPoolExecutor(max_workers=8) as pool:
        for row, (fire, n, keys) in zip(chosen, pool.map(count, chosen), strict=True):
            shots.update(fire)
            fields[keys] += 1
            coverage[row['map']] += int(n > 0)
            steps += n
    guns = Counter({k: shots[k] for k in GUN_IDS + OTHER_GUNS})
    print('player_sound columns', fields)
    print('demos with usable steps', coverage, 'steps', steps)
    print('other weapon_fire events', shots - guns)
    print('firearm events', guns.total(), 'legacy six', sum(guns[k] for k in GUN_IDS))
    total = 0
    for name, n in guns.most_common():
        total += n
        print(name, n, f'{total/guns.total():.2%}')


if __name__ == '__main__':
    main()
