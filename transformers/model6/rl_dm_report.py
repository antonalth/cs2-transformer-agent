"""Aggregate complete, matched vision-policy test worlds without joining lives."""
import argparse
import json

import numpy as np

from .rl_density import lives, spawn_stats
from .rl_team_report import exploration
from .team_env import OUT, contacts
from .dm_curriculum import DEFAULT_SEATS, LEVELS, FRAMES


def aggregate(records, areas):
    data = np.concatenate(records, axis=1)
    coverage = np.concatenate(areas, axis=1)
    row = contacts(data)
    minutes = float(data[..., 5].sum())/(64*60)
    if minutes <= 0:
        raise ValueError('empty trial')
    row.update(lives(data, coverage))
    row.update(spawn_stats(data))
    row.update(exploration(data, coverage))
    row.update(player_minutes=round(minutes, 3), damage=int(data[..., 1].sum()),
               damage_per_min=round(float(data[..., 1].sum())/minutes, 2),
               kills_per_min=round(row['kills']/minutes, 3),
               deaths_per_min=round(row['deaths']/minutes, 3),
               areas_per_min=round(int(coverage.sum())/minutes, 2),
               kills_per_death=round(row['kills']/row['deaths'], 4) if row['deaths'] else None)
    return row


def compare(prefix, policy_only=False):
    common = None
    participants = {}
    report = {}
    settings = dict(zip(('easy', 'medium', 'normal'), LEVELS, strict=True))
    settings['original'] = (0, 12)
    for level, config in settings.items():
        path = OUT/'persistent'/f'{prefix}_{level}'
        meta = json.loads((path/'run.json').read_text())
        if (meta['level'] != level or (meta['spacing'], meta['reaction']) != config
                or meta['seats'] != DEFAULT_SEATS or not (policy_only or meta['compare'])
                or len(set(meta['seeds'])) != meta['worlds']):
            raise ValueError(f'invalid trial metadata for {level}')
        signature = {k: meta[k] for k in ('checkpoint', 'checkpoint_hash', 'reference', 'seeds', 'hashes')}
        if common and common != signature:
            raise ValueError('different models, libraries or seeds')
        common = signature
        result = dict(spacing=config[0], reaction=config[1])
        labels = ('policy',) if policy_only else ('initial', 'policy')
        for label in labels:
            records, areas, worlds = [], [], []
            for seed in meta['seeds']:
                with np.load(path/f'{label}-{seed}.npz', allow_pickle=False) as z:
                    data, visits, end = z['records'], z['new_areas'], z['outcome']
                if (data.shape != (FRAMES, DEFAULT_SEATS, 6) or end.shape != (DEFAULT_SEATS, 8)
                        or visits.shape != data.shape[:2] or not np.isfinite(data).all()
                        or not np.isfinite(end).all() or not (end[:, 5] == end[0, 5]).all()
                        or end[0, 5] not in (0, 1) or len(np.unique(end[:, 6])) != DEFAULT_SEATS
                        or not (end[:, 1] == 1).all() or not (end[:, 4] == 4*FRAMES).all()
                        or not ((data[..., 5] > 0) & (data[..., 5] <= 4)).all()):
                    raise ValueError(f'incomplete world {path} {seed}')
                np.testing.assert_array_equal(participants.setdefault(seed, end[:, 5:7]), end[:, 5:7])
                records.append(data)
                areas.append(visits)
                worlds.append(dict(seed=seed, side=int(end[0, 5]), damage=int(data[..., 1].sum()),
                                   kills=int(data[..., 3].sum()), deaths=int(data[..., 4].sum())))
            if sum(w['side'] for w in worlds)*2 != len(worlds):
                raise ValueError('unbalanced sides')
            result[label] = dict(**aggregate(records, areas), worlds=worlds)
        report[level] = result
    return dict(**common, levels=report)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('prefix')
    p.add_argument('--policy-only', action='store_true')
    args = p.parse_args()
    if not args.prefix.isidentifier():
        p.error('supply the common run prefix')
    print(json.dumps(compare(args.prefix, args.policy_only), allow_nan=False, indent=2))
