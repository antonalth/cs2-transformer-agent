"""Fixed development bank for a five-second human lead-in and live branches."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import numpy as np
from .handover_prepare import ROOT, OUT, select


def main():
    records = [
        r
        for r in json.loads((ROOT / 'index.json').read_bytes())
        if r['map'] == 'de_dust2' and r['split'] == 'dev'
    ]
    with ThreadPoolExecutor(5) as pool:
        cases = [
            c for group in pool.map(partial(select, lead=80, require_quiet=False), records) for c in group
        ]
    np.random.default_rng(11621).shuffle(cases)
    info, *cols = zip(*cases)
    with np.load(OUT / 'train.npz') as z:
        training = json.loads(str(z['info']))
    assert not {r['series'] for r in info}.intersection(r['series'] for r in training)
    print(len(info), 'rounds', len({r['sha'] for r in info}), 'demos')
    np.savez(
        OUT / 'prefix.npz',
        info=json.dumps(info),
        **dict(zip(('scene', 'hud', 'status', 'mouse', 'buttons'), map(np.stack, cols), strict=True))
    )


if __name__ == '__main__':
    main()
