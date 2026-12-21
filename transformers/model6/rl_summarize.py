"""Combine matched suite runs. All rates exclude episodes completed during human control."""

import argparse
import json
from pathlib import Path
import numpy as np

ROOT = Path('/out/suite')


def summarize(rows, columns, decisions):
    raw = dict(zip(columns, rows.T, strict=True))
    valid = raw['eligible'].astype(bool)
    n = int(valid.sum())
    if not n:
        return dict(n=0, excluded=len(rows))
    v = {k: a[valid].astype(float) for k, a in raw.items()}
    w, l, end = (int(v[k].sum()) for k in ('win', 'loss', 'done'))
    ticks = v['ticks'].sum()
    assert ticks > 0 and w + l <= end <= n

    def rate(a, b):
        return float(a / b) if b else None

    return dict(
        n=n,
        excluded=len(rows) - n,
        wins=w,
        losses=l,
        unresolved=n - w - l,
        terminal_other=end - w - l,
        truncated=n - end,
        win_pct=100 * w / n,
        active_seconds=float(ticks / 64 / n),
        reached=int((v['ticks'] == decisions * 4).sum()),
        reward=float(v['reward'].mean()),
        mean_path=float(v['path'].mean()),
        mean_displacement=float(v['displacement'].mean()),
        median_displacement=float(np.median(v['displacement'])),
        displacement_over_path=rate(v['displacement'].sum(), v['path'].sum()),
        stationary_pct=rate(100 * v['stationary'].sum(), ticks),
        stalled_pct=rate(100 * v['stalled_seconds'].sum(), v['whole_seconds'].sum()),
        switches_s=rate(64 * v['switches'].sum(), ticks),
        turn_s=rate(64 * v['turn'].sum(), ticks),
        camera_change_tick=rate(v['camera_change'].sum(), ticks - n),
        primary_pct=rate(100 * v['primary_ticks'].sum(), ticks),
        move_pct=rate(100 * v['move_ticks'].sum(), ticks),
        pitch_limit_pct=rate(100 * v['pitch_limit'].sum(), ticks),
    )


def main(args):
    groups = {}
    meta = {}
    check = None
    masks = {}
    for name in args.names:
        with np.load(ROOT / f'{name}.npz') as z:
            m = json.loads(str(z['info']))
            identity = {
                k: m.get(k)
                for k in (
                    'version',
                    'map',
                    'model',
                    'sim',
                    'renderer',
                    'batch',
                    'columns',
                    'cuts',
                    'ids',
                    'starts',
                    'prefix_sha',
                )
            }
            if check is None:
                check = identity
            elif check != identity:
                raise ValueError(f'unmatched suite {name}: {[k for k in check if identity[k]!=check[k]]}')
            meta[name] = dict(args=m['args'], decoder=m['decoder'], head=m['head'])
            cases = groups[name] = {}
            for case, cuts in m['cuts'].items():
                a = z[case]
                mask = a[:, :, 0]
                np.testing.assert_array_equal(mask, masks.setdefault(case, mask))
                cases[case] = {str(t): summarize(a[:, i], m['columns'], t) for i, t in enumerate(cuts)}
                r = cases[case][str(cuts[-1])]
                print(
                    name,
                    case,
                    r['n'],
                    r.get('wins'),
                    r.get('losses'),
                    r.get('reached'),
                    *(round(r.get(k) or 0, 2) for k in ('mean_displacement', 'switches_s', 'stalled_pct')),
                )
    with (ROOT / f'{args.out}.json').open('w') as f:
        json.dump(dict(protocol=check, models=meta, scores=groups), f, indent=2, allow_nan=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out')
    p.add_argument('names', nargs='+')
    args = p.parse_args()
    if not all(name.isidentifier() for name in [args.out, *args.names]):
        p.error('invalid run identifier')
    main(args)
