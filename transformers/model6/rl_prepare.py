"""Small training-only bank using the same selectors as the held-out handovers."""

from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np

from .handover_prepare import ROOT, OUT, select


def main():
    with np.load('/work/handover/duels.npz') as z:
        dev = json.loads(str(z['info']))
    held = {r['series'] for r in dev}
    records = [
        r
        for r in json.loads((ROOT / 'index.json').read_bytes())
        if r['map'] == 'de_dust2' and r['split'] == 'train' and r['series'] not in held
    ]
    rng = np.random.default_rng(907)
    rng.shuffle(records)
    cases = []
    with ThreadPoolExecutor(5) as pool:
        for i in range(0, len(records), 32):
            for rows in pool.map(select, records[i : i + 32]):
                cases.extend(rows)
            print(i, len(cases))
            if len(cases) >= 768:
                break
    rng.shuffle(cases)
    info, *cols = zip(*cases[:768])
    assert not {r['sha'] for r in dev}.intersection(r['sha'] for r in info)
    print(len(info), 'rounds from', len({r['sha'] for r in info}), 'demos')
    np.savez(
        OUT / 'train.npz',
        info=json.dumps(info),
        **dict(zip(('scene', 'hud', 'status', 'mouse', 'buttons'), map(np.stack, cols), strict=True))
    )


if __name__ == '__main__':
    main()
