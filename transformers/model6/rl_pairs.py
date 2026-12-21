"""Report paired round outcomes only after verifying compatible simulator starts."""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path('/out/persistent')
CASES = ('short', 'full', 'team')


def scores(x, reference):
    win = x[:, 2] == 1
    row = dict(n=len(x), wins=int(win.sum()), losses=int((x[:, 2] < 0).sum()),
               clock_wins=int((win & (x[:, 3] == 4)).sum()),
               after_departure=int((x[:, 0] < x[:, 4]).sum()))
    for label, opponent in reference.items():
        np.testing.assert_array_equal(x[:, 5:7], opponent[:, 5:7])
        ref = opponent[:, 2] == 1
        delta = win.astype(float) - ref
        draws = np.random.default_rng(42).choice(delta, size=(5000, len(x))).mean(1)
        row[label] = dict(gained=int((win & ~ref).sum()), lost=int((ref & ~win).sum()),
                          pp=round(100*delta.mean(), 2),
                          interval=np.round(np.percentile(draws, (2.5, 97.5))*100, 2).tolist())
    return row


def read(name, hashes):
    run, tag = name.split('/')
    if not run.isidentifier() or not (tag.isidentifier() or tag.isdecimal()):
        raise ValueError('expected run/tag')
    base = ROOT / run
    meta = json.loads((base / 'run.json').read_text())
    if meta['args']['seats'] != 1 or (hashes and meta['hashes'] != hashes):
        raise ValueError('input or player-count mismatch')
    data = {}
    for case in CASES:
        x = np.load(base / f'{tag}-{case}.npy', allow_pickle=False)
        if (x.ndim != 2 or x.shape[1] != 8 or not np.isfinite(x).all()
                or not (x[:, 1] == 1).all() or not np.isin(x[:, 3], (1, 2, 3, 4)).all()
                or (case != 'short' and not (abs(x[:, 2]) == 1).all())):
            raise ValueError(f'incomplete results for {name} {case}')
        data[case] = x
    return data, meta['hashes']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('controls', help='prefix passed to round4.sh controls')
    parser.add_argument('runs', nargs='*', help='one or more run/milestone identifiers')
    args = parser.parse_args()
    if not args.controls.isidentifier():
        parser.error('expected a simple control prefix')
    ref, hashes = {}, None
    for ctrl in ('idle', 'policy', 'native'):
        run = f'{args.controls}_{ctrl}'
        tag = 'initial' if ctrl == 'policy' and (ROOT/run/'initial.json').exists() else ctrl
        ref[ctrl], hashes = read(f'{run}/{tag}', hashes)
    report = {}
    for label in [*ref, *args.runs]:
        data = ref[label] if label in ref else read(label, hashes)[0]
        report[label] = {}
        for case in CASES:
            baselines = {k: ref[k][case] for k in ('idle', 'policy') if k != label}
            report[label][case] = scores(data[case], baselines)
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
