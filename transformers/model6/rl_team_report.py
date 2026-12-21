"""Compare saved team evaluations at the same milestone on matched starts."""
import argparse
import json

import numpy as np

from .rl_density import lives
from .team_env import OUT, contacts

ROOT = OUT/'persistent'


def exploration(records, areas):
    """Include the unfinished last life and ignore movement on earlier lives."""
    deaths = records[..., 4] > 0
    starts = records.shape[1] + int(deaths[:-1].sum())
    away = np.zeros_like(areas)
    for t in range(1, len(records)):
        away[t] = (away[t-1] | areas[t-1]) & ~deaths[t-1]
    return dict(cells_per_start=round(int(areas.sum())/starts, 3),
                kills_after_leaving=int(records[..., 3][away].sum()),
                damage_after_leaving=round(float(records[..., 1][away].sum()), 1))


def read(name, tag, seats):
    base = ROOT/name
    cfg = json.loads((base/'run.json').read_text())
    summary = json.loads((base/f'{tag}.json').read_text())
    with np.load(base/f'{tag}.npz', allow_pickle=False) as z:
        rec, end, areas = z['records'], z['outcome'], z.get('new_areas')
    if (seats != summary['learned_per_world'] or end.shape != (seats*summary['worlds'], 8)
            or rec.shape[1:] != (len(end), 6) or not np.isfinite(rec).all()
            or not (end[:, 1] == 1).all() or not np.isfinite(end).all()):
        raise ValueError(f'incomplete evaluation in {name}/{tag}')
    out = contacts(rec)
    seconds = float(rec[..., 5].sum()/64)
    out.update(damage_per_min=round(60*float(rec[..., 1].sum())/seconds, 2),
               kills_per_min=round(60*out['kills']/seconds, 3),
               deaths_per_min=round(60*out['deaths']/seconds, 3))
    if areas is not None:
        out.update(new_areas_per_min=round(60*int(areas.sum())/seconds, 2))
    if seats == 15:
        if len(rec) != 960 or not (end[:, 4] == 3840).all():
            raise ValueError('expected full 60-second deathmatch')
        out.update(lives(rec, areas))
        if areas is not None:
            out.update(exploration(rec, areas))
    else:
        if not (np.abs(end[:, 2]) == 1).all() or not (end[:, 2].reshape(-1, seats) == end[::seats, 2:3]).all():
            raise ValueError('inconsistent team outcomes')
        out.update(wins=int((end[::seats, 2] == 1).sum()), rounds=len(end)//seats)
    return out, end, summary['seed'], cfg


def compare(baseline, runs, tag, seats):
    initial, ref, seed, source = read(baseline, 'evaluation', seats)
    report, hashes = {'baseline': initial}, None
    for run in runs:
        row, end, other_seed, cfg = read(run, tag, seats)
        # The optional curriculum library only generates training data.
        # Both fixed evaluation scenarios always use the original libteam.
        common = {k: v for k, v in cfg['hashes'].items() if k != 'libcurriculum.so'}
        if (seed != other_seed or cfg['args']['checkpoint'] != source['checkpoint']
                or (hashes is not None and hashes != common)):
            raise ValueError('different seeds, starting weights or training inputs')
        hashes = common
        np.testing.assert_array_equal(end[:, 5:7], ref[:, 5:7])
        if seats == 5:
            win, prev = end[::seats, 2] > 0, ref[::seats, 2] > 0
            row.update(gained=int((win & ~prev).sum()), lost=int((prev & ~win).sum()))
        report[run] = row
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('runs', nargs='+')
    parser.add_argument('--dm-base', default='areas63')
    parser.add_argument('--round-base', default='start63')
    parser.add_argument('--dm-only', action='store_true')
    args = parser.parse_args()
    if not args.tag.isdecimal() or not all(n.isidentifier() for n in [*args.runs, args.dm_base, args.round_base]):
        parser.error('expected a numeric milestone and simple identifiers')
    report = dict(dm=compare(args.dm_base, args.runs, args.tag+'-dm', 15))
    if not args.dm_only:
        report['round'] = compare(args.round_base, args.runs, args.tag, 5)
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
