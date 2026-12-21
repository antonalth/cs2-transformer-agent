"""Recount contacts over full evaluations, preserving each individual POV."""
import argparse
import json

import numpy as np

from .team_env import contacts, OUT


def spawn_stats(records):
    """First events per life, including respawns. Keep the final open life.

    For fixed-horizon probabilities, exclude spawns too near the end of the
    recording, even when they had an event, so fast events aren't favored.
    """
    starts = []
    for trace in records.transpose(1, 0, 2):
        # A normal round may end before the other worlds in its batch.
        trace = trace[trace[:, 5] > 0]
        i = 0
        for stop in [*(np.flatnonzero(trace[:, 4] > 0) + 1), len(trace)]:
            if stop == i:
                continue
            life = trace[i:stop]
            visible = np.flatnonzero(life[:, 0])
            damage = np.flatnonzero((life[:, 1] + life[:, 2]) > 0)
            starts.append(((len(trace)-i)/16, visible[0]/16 if visible.size else np.inf,
                           (damage[0]+1)/16 if damage.size else np.inf,
                           life[:, 5].sum()/64 if life[-1, 4] else np.inf))
            i = stop
    if not starts:
        raise ValueError('no active decisions')
    remaining, seen, damage, death = np.asarray(starts).T
    first = np.minimum(seen, damage)

    def median(x):
        found = x[np.isfinite(x)]
        return round(float(np.median(found)), 3) if len(found) else None

    def pct(horizon, mask):
        eligible = remaining >= horizon
        return round(100*float(mask[eligible].mean()), 2) if eligible.any() else None

    return dict(starts=len(starts), first_contact_s=median(first), first_damage_s=median(damage),
                first_sight_s=median(seen), visible_at_start_pct=pct(0, seen == 0),
                dead_by_1s_pct=pct(1, death <= 1), contact_by_3s_pct=pct(3, first <= 3),
                no_contact_10s_pct=pct(10, first > 10),
                unseen_death_3s_pct=pct(3, (death <= 3) & ~np.isfinite(seen)))


def lives(data, areas=None):
    """Report completed lives only. A life still in progress at timeout is censored."""
    completed = []
    for seat, trace in enumerate(data.transpose(1, 0, 2)):
        start = 0
        for death in np.flatnonzero(trace[:, 4] > 0):
            life = trace[start:death+1]
            completed.append((life[:, 5].sum()/64., life[:, 0].any(), life[:, 1].any(), life[0, 0],
                              0 if areas is None else areas[start:death+1, seat].sum()))
            start = death + 1
    result = dict(completed_lives=len(completed))
    if not completed:
        return result
    duration, seen, dealt, initial, cells = np.array(completed).T
    result.update(median_life_s=float(np.median(duration)), deaths_within_1s=int((duration <= 1).sum()),
                  deaths_within_2s=int((duration <= 2).sum()), deaths_unseen=int((seen == 0).sum()),
                  lives_with_damage=int(dealt.sum()), visible_at_spawn=int(initial.sum()),
                  early_deaths_visible_at_spawn=int(((duration <= 1) & (initial > 0)).sum()),
                  early_deaths_unseen=int(((duration <= 1) & (seen == 0)).sum()))
    if areas is not None:
        result.update(deaths_in_spawn_cell=int((cells == 0).sum()),
                      median_new_cells=float(np.median(cells)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+')
    parser.add_argument('--tag', default='evaluation')
    args = parser.parse_args()
    if not all(name.isidentifier() for name in args.runs) or not (
        args.tag == 'evaluation' or args.tag.removesuffix('-dm').isdecimal()
    ):
        parser.error('expected run identifiers and evaluation, milestone, or milestone-dm')
    items, visits = [], []
    for name in args.runs:
        with np.load(OUT/'persistent'/name/f'{args.tag}.npz', allow_pickle=False) as z:
            data = z['records']
            areas = z.get('new_areas')
        print(name, json.dumps({**contacts(data), **lives(data, areas), **spawn_stats(data)}))
        items.append(data)
        if areas is not None:
            visits.append(areas)
    if len(items) > 1:
        if len(set(len(x) for x in items)) != 1:
            parser.error('pool only runs of the same duration')
        data = np.concatenate(items, axis=1)
        areas = np.concatenate(visits, axis=1) if len(visits) == len(items) else None
        print('pooled', json.dumps({**contacts(data), **lives(data, areas), **spawn_stats(data)}))


if __name__ == '__main__':
    main()
