"""Long-horizon external check on the independent recorded-video development split."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile

import numpy as np

from .data import recordings, ticks, frames
from .index import digest
from .seven_prepare import MAPS

WORK = Path('/work')
ROOT = Path('/seven')
DATA = Path('/data')
CACHE = ROOT/'real60'


def prepare(count):
    CACHE.mkdir(exist_ok=True)
    metadata = json.loads((WORK/'splits.json').read_text())
    train = {g for r in json.loads((ROOT/'preview.json').read_text()) if r['split'] == 'train'
             for g in r['groups']}
    pool = list(recordings(WORK, 'dev'))
    rng = np.random.default_rng(763)
    rng.shuffle(pool)

    def decode(name):
        used, chosen = set(), []
        for r in pool:
            if r['map'] != name or not r['freeze'] or r['stop'] - r['freeze'] < 3904:
                continue
            if metadata['groups'][r['demo']] in train:
                raise ValueError(f'overlap with OpenCS2 training {name}')
            key = r['demo'], r['round']
            if key in used:
                continue
            # Nominal 32 Hz recording clock, future controls at ticks (t, t+4].
            first = (r['freeze']-r['start']+1)//2 + 16
            start = r['start'] + first*2
            filename = digest(f"{r['video']}:{first}".encode())+'.npz'
            path = CACHE/filename
            if not path.exists():
                mouse, buttons = ticks(DATA, r, start+1, start+3841)
                if not np.isfinite(mouse).all():
                    continue
                rgb, _ = frames(DATA/r['video'], first, 960, stride=2)
                with tempfile.NamedTemporaryFile(dir=CACHE) as tmp:
                    np.savez(tmp, rgb=rgb, mouse=mouse.reshape(960, 4, 2), keys=buttons.reshape(960, 4, -1))
                    tmp.flush()
                    path.hardlink_to(tmp.name)
            chosen.append(dict(file=filename, map=name, demo=r['demo'], video=r['video'], tick=start))
            used.add(key)
            if len(chosen) == count:
                break
        print(name, len(chosen), 'recorded minutes', len({r['demo'] for r in chosen}), 'demos')
        if len(chosen) < count:
            raise ValueError(f'insufficient valid minutes on {name}')
        return chosen

    names = sorted({r['map'] for r in pool} & set(MAPS))
    with ThreadPoolExecutor(6) as executor:
        manifest = [r for group in executor.map(decode, names) for r in group]
    tmp = CACHE/'clips.tmp'
    tmp.write_text(json.dumps(manifest))
    tmp.replace(CACHE/'clips.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', type=int, default=12)
    prepare(parser.parse_args().count)
