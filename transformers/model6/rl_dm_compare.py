"""Audit paired solo FFA trials, resampling whole matches instead of individual frames."""
import argparse
import base64
import json
from collections import Counter

import numpy as np

from .rl_dm_score import ffa_counts
from .rl_dm_routes import distinct_destinations, progress
from .team_env import OUT, PRIORS


def inactive(rec, pos):
    """Measure the union of quiet, stationary intervals as a fraction of match time."""
    spans = []
    for seat in range(rec.shape[1]):
        mask = np.zeros(len(rec), dtype=bool)
        start = 0
        for stop in [*(np.flatnonzero(rec[:, seat, 4])+1), len(rec)]:
            for t in range(start, stop-48):
                if rec[t:t+49, seat, :3].any():
                    continue
                delta = pos[t:t+49, seat, :2]-pos[t, seat, :2]
                if np.linalg.norm(delta, axis=-1).max() < 32:
                    mask[t:t+49] = True
            start = stop
        limits = np.flatnonzero(np.diff(np.r_[False, mask, False]))
        duration = (limits[1::2]-limits[::2])/16
        spans.append((100*mask.mean(), duration.max(initial=0)))
    return np.array(spans)


def paired(a, b):
    fields = ('players', 'worlds', 'seeds', 'duration', 'level', 'simulator_hash')
    left, right = (json.loads((d/'run.json').read_text()) for d in (a, b))
    if (not left.get('solo') or not right.get('solo') or left['duration'] != 60
            or any(left[k] != right[k] for k in fields)):
        raise ValueError('expected matched full solo evaluations')
    rows = []
    inactivity = []
    scores = [Counter(), Counter()]
    boards = [[], []]
    coverage = [[], []]
    for seed in left['seeds']:
        pair = []
        pauses = []
        starts = []
        for d in (a, b):
            with np.load(d/f'{seed}.npz', allow_pickle=False) as z:
                rec, end, pos = z['records'], z['outcome'], z['positions']
                if (rec.shape != (960, left['worlds'], 6) or not np.all(end[:, 4] == 3840)
                        or not np.all(end[:, 1] == 1) or not np.isfinite(pos).all()
                        or not np.all((rec[..., 5]>0) & (rec[..., 5]<=4))):
                    raise ValueError('incomplete trial')
                attribution = ffa_counts(z['eliminations'], end, rec, 1, boards=boards[len(pair)])
                if attribution['policy_vs_policy']:
                    raise ValueError('a solo world contains multiple policies')
                scores[len(pair)].update(attribution)
                _, novel = progress(pos, rec)
                coverage[len(pair)].append(distinct_destinations(pos, novel))
                starts.append(np.column_stack([end[:, 5:7], pos[0]]))
                pair.append(rec.sum(0)[:, [3, 4]].astype(int))
                pauses.append(inactive(rec, pos))
        np.testing.assert_array_equal(*starts)
        rows.append(np.stack(pair, axis=1))
        inactivity.append(np.stack(pauses, axis=1))
    standings = [dict(mean_rank=round(score['rank_sum']/score['worlds'], 2),
                      bot_kills_per_match=round(score['bot_kills']/score['worlds']/(left['players']-1), 2),
                      leader_gap=round(score['gap_sum']/score['worlds'], 2),
                      best_bot=round(score['best_bot_sum']/score['worlds'], 2),
                      first=score['first'], tied_first=score['tied_first'], top_three=score['top_three'],
                      above_median=score['above_median'], zero_kills=score['zero_kills'])
                 for score in scores]
    change = {}
    for field in ('rank', 'leader_gap'):
        old, new = [np.concatenate([row[field] for row in group]) for group in boards]
        indices = np.random.default_rng(70519).integers(len(old), size=(10000, len(old)))
        gain = (old-new)[indices].mean(1)
        change[field+'_improvement_interval'] = np.quantile(gain, [.025, .975]).round(3).tolist()
    before, after = [np.concatenate(rows) for rows in coverage]
    change['walked_destinations'] = [round(float(x.mean()), 2) for x in (before, after)]
    change['walked_gain_interval'] = np.quantile((after-before)[indices].mean(1), [.025, .975]).round(3).tolist()
    return np.concatenate(rows), left, np.concatenate(inactivity), standings, change


def compare(rows):
    n = len(rows)
    indices = np.random.default_rng(70519).integers(n, size=(10000, n))
    samples = rows[indices].sum(1)
    def interval(x):
        return np.quantile(x, [.025, .975]).round(3).tolist()
    base, final = rows.sum(0)
    return dict(matches=n, baseline=base.tolist(), candidate=final.tolist(),
                more_kills=int((rows[:, 1, 0] > rows[:, 0, 0]).sum()),
                same_kills=int((rows[:, 1, 0] == rows[:, 0, 0]).sum()),
                candidate_kd_interval=interval(samples[:, 1, 0]/np.maximum(samples[:, 1, 1], 1)),
                kd_difference_interval=interval(samples[:, 1, 0]/np.maximum(samples[:, 1, 1], 1)
                                                - samples[:, 0, 0]/np.maximum(samples[:, 0, 1], 1)),
                additional_kills_per_minute_interval=interval((samples[:, 1, 0]-samples[:, 0, 0])/n))


def paths(a, b, cfg, seed=None):
    # A compact 4 Hz display trace, plus every life boundary and scoring event.
    # Position is quantized to one simulation unit. There are no opponent tracks.
    if seed is None:
        seed = cfg['seeds'][0]
    if seed not in cfg['seeds']:
        raise ValueError('route seed absent from the matched evaluation')
    origin = np.array([-2400, -1250])
    width = 4608
    with np.load(PRIORS, allow_pickle=False) as prior:
        pose = prior['scene'][..., :90].reshape(-1, 9)
        live = pose[pose[:, 7] > 0, :2]
    grid = np.histogram2d(*(live-origin).T, bins=144, range=((0, width), (0, width)))[0]
    backdrop = np.clip(np.log1p(grid.T)*48, 0, 255).astype('u1')
    def encode(arr):
        return base64.b64encode(arr.tobytes()).decode('ascii')
    traces = []
    boards = []
    for d in (a, b):
        with np.load(d/f"{seed}.npz", allow_pickle=False) as z:
            p, r, events = z['positions'], z['records'], z['eliminations']
            slots = z['outcome'][:, 6].astype(int)
        t, w, v = np.where((events > 0) & (events != 31))
        owner = events[t, w, v].astype(int)-1
        ok = owner != v
        kills = np.zeros_like(events, dtype=np.int16)
        np.add.at(kills, (t[ok], w[ok], owner[ok]), 1)
        scores = kills.cumsum(0)
        own = scores[:, np.arange(len(slots)), slots]
        np.testing.assert_array_equal(own, r[..., 3].cumsum(0))
        opponents = scores[:, np.arange(cfg['players']) != slots[:, None]].reshape(
            len(scores), len(slots), cfg['players']-1)
        # Snapshot just after each fourth decision. Encode twice the midrank
        # so a tied placement such as 2.5 stays exact.
        ahead = (opponents > own[..., None]).sum(2)
        ties = (opponents == own[..., None]).sum(2)
        board = np.stack((2+2*ahead+ties, opponents.max(2)), axis=-1)[3::4]
        boards.append([encode(row.astype('<u2')) for row in board.transpose(1, 0, 2)])
        xy = np.rint(p[..., :2]-origin)
        if not ((xy>=0) & (xy<width)).all():
            raise ValueError('positions exceed path bounds')
        cohort = []
        for seat in range(cfg['worlds']):
            keep = np.arange(len(p))%4 == 0
            keep[-1] = True
            event = r[:, seat, 3:5].any(1)
            keep |= event
            keep[1:] |= event[:-1]
            record = np.column_stack([np.flatnonzero(keep), xy[keep, seat],
                                      r[keep, seat, 3]*2 + r[keep, seat, 4]])
            cohort.append(encode(record.astype('<u2')))
        traces.append(cohort)
    return dict(size=width, seed=seed, backdrop=encode(backdrop), traces=traces,
                boards=boards, players=cfg['players'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline')
    parser.add_argument('candidate')
    parser.add_argument('--paths', action='store_true')
    parser.add_argument('--path-seed', type=int)
    args = parser.parse_args()
    if not args.baseline.isidentifier() or not args.candidate.isidentifier():
        parser.error('expected run identifiers')
    base, chosen = (OUT/'persistent'/d for d in (args.baseline, args.candidate))
    matched, config, idle, standings, intervals = paired(base, chosen)
    report = compare(matched)
    report.update(**intervals, baseline_run=args.baseline, candidate_run=args.candidate,
                  standings=standings, inactive_match_pct=idle[:, :, 0].mean(0).round(2).tolist(),
                  matches_with_10s_pause=(idle[:, :, 1]>=10).sum(0).tolist())
    print(report)
    (chosen/'paired.json').write_text(json.dumps(report, indent=2))
    if args.paths or args.path_seed is not None:
        traces = paths(base, chosen, config, args.path_seed)
        (chosen/'paths.json').write_text(json.dumps(traces, separators=(',', ':')))
