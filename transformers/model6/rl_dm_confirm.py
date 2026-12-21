"""Confirm offline behavior on held-out demonstrations and matched simulator starts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from . import rl_dm_habits as habits
from . import rl_dm_style as style
from .rl_dm_compare import paired, compare


def build():
    index = json.loads(Path('/seven/index.json').read_text())
    rows = [r for r in index if r['map'] == 'de_dust2' and r['split'] == 'test']
    previous = [r for r in index if r['split'] != 'test']
    if (not rows or len({r['sha'] for r in rows}) != len(rows)
            or any({r[key] for r in rows} & {r[key] for r in previous} for key in ('sha', 'series'))):
        raise ValueError('invalid test series')
    with ThreadPoolExecutor(5) as pool:
        x = style.combine(list(pool.map(style.samples, rows)))
    demos = [r['sha'] for r in rows]
    print('Independent series', len(set(r['series'] for r in rows)), 'demos', len(demos))
    summary = dict(style=style.similarity(x, 'train'), habits=habits.report(x, 'train'))
    for dest, values in ((style.ASSET.with_name(style.ASSET.stem+'_test.npz'),
                          {k: style.histogram(x, k) for k in style.SHAPES}),
                         (habits.where('test'), habits.tables(x))):
        temp = dest.with_suffix('.partial.npz')
        np.savez_compressed(temp, demos=demos, summary=json.dumps(summary, allow_nan=False), **values)
        temp.replace(dest)
    print(summary)


def by_world(name, cfg, split):
    terms = []
    for seed in cfg['seeds']:
        with np.load(style.ROOT/name/f'{seed}.npz') as raw:
            x = style.trace(raw)
        m = habits.measure(x)
        n = cfg['worlds']
        def count(mask, weights=None):
            return np.bincount(x['lane'][mask], weights=weights, minlength=n)
        small = (x['net'] > 1) & (x['net'] <= 4)
        moving, quiet = x['moving'], m['quiet']
        all_windows = np.ones(len(quiet), dtype=bool)
        row = dict(direct_small_turns=(count(small & (x['net'] > .9*x['length'])), count(small)),
                   strafe_fraction=(count(moving, x['lateral'][moving]), count(moving)),
                   changes_per_second=(count(moving, 2*x['switch'][moving]), count(moving)),
                   quiet_holds=(count(quiet & m['hold']), count(quiet)),
                   primary_duty=(count(all_windows, x['press']/8), count(all_windows)),
                   quiet_backtrack=(count(quiet, m['jitter'][quiet]), count(quiet)),
                   active_backtrack=(count(~quiet, m['jitter'][~quiet]), count(~quiet)),
                   stationary_camera=(count(x['length'] < .1), count(all_windows)))
        for _, label, use, selected, mass in habits.view_samples(m, habits.reference(split)):
            row[label+'_joint'] = (count(selected, mass), count(use))
        terms.append(np.stack(list(row.values()), axis=-1).transpose(1, 0, 2))
    return list(row), np.concatenate(terms)


def intervals(a, b, cfg, split):
    keys, x = by_world(a, cfg, split)
    _, y = by_world(b, cfg, split)
    # Bootstrap matches in pairs so overlapping half-seconds never count
    # as independent observations. A world with more samples has more weight.
    n = len(x)
    w = np.random.default_rng(18137).multinomial(n, [1/n]*n, size=5000).astype(float)
    def draw(terms):
        return (w @ terms[:, 0]) / (w @ terms[:, 1]).clip(min=1)
    delta = draw(y)-draw(x)
    return dict(zip(keys, np.quantile(delta, [.025, .975], axis=0).T.tolist()))


def matched_views(samples, ref):
    """Compare orientation at the same locations, with fixed human weights.

    Both policies have to visit the zone. Do this separately in motion and
    during a pause. Report the human mass retained by this restriction.
    """
    results = {}
    for mode, label in enumerate(('travel', 'hold')):
        support = ref['support'][mode]
        counts = []
        for m in samples:
            use = m['quiet'] & (m['hold'] == mode)
            zone = m['zone'][use]
            weight = ref['mass'][mode, zone, m['yaw'][use], m['pitch'][use]]
            counts.append((np.bincount(zone, minlength=len(support)),
                           np.bincount(zone, weights=weight, minlength=len(support))))
        common = (support >= 16) & (counts[0][0] >= 8) & (counts[1][0] >= 8)
        if not common.any():
            raise ValueError('too few shared zones')
        w = support[common].astype(float)
        scores = [float(np.average(total[common]/n[common], weights=w)) for n, total in counts]
        results[label] = dict(zones=int(common.sum()), reference_fraction=float(w.sum()/support.sum()),
                              baseline=scores[0], candidate=scores[1])
    return results


def confirm(base, candidate, split):
    root = style.ROOT
    matched, cfg, _, standings, change = paired(root/base, root/candidate)
    report = dict(base=base, candidate=candidate, seeds=cfg['seeds'], split=split,
                  outcomes=compare(matched), standings=standings, **change)
    measured = []
    for name in (base, candidate):
        x = style.evaluation(name)
        measured.append(habits.measure(x))
        report[name] = dict(style=style.similarity(x, split), habits=habits.report(x, split))
    report['matched_views'] = matched_views(measured, habits.reference(split))
    report['style_change'] = intervals(base, candidate, cfg, split)
    path = root/candidate/f'confirmation_{split}.json'
    path.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(path, report['style_change'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build', action='store_true')
    p.add_argument('--split', choices=['dev', 'test'], default='test')
    p.add_argument('names', nargs='*')
    args = p.parse_args()
    if (args.names and (len(args.names) < 2 or not all(n.isidentifier() for n in args.names)
                        or len(set(args.names)) != len(args.names))) or not (args.build or args.names):
        p.error('supply the baseline followed by candidates, or --build')
    if args.build:
        build()
    for name in args.names[1:]:
        confirm(args.names[0], name, args.split)
