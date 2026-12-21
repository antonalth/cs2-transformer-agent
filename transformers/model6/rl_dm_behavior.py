"""Audit movement, camera changes and independent match results on complete solo trials."""
import argparse
import json

import numpy as np

from .rl_dm_motion import HUMAN, ROOT, distribution, histogram, windows, totals
from .rl_dm_routes import distinct_destinations, load_routes, progress, sequences
from .rl_dm_compare import inactive
from .rl_dm_score import ffa_counts, standings


def quantiles(x):
    return [round(float(z), 3) for z in np.percentile(x, [50, 95, 99, 99.9])]


def life_scores(rec):
    return streaks(rec[..., 3], rec[..., 4])


def live_standings(snapshots):
    """Who led at each checkpoint, using only the scores up to that point."""
    rows = []
    for scores in np.concatenate(snapshots, axis=1):
        ours, bots = scores[:, 0], scores[:, 1:]
        board = standings(ours, bots)
        gap = board['leader_gap']
        rows.append(dict(mean_rank=round(float(board['rank'].mean()), 2),
                         mean_gap=round(float(gap.mean()), 2),
                         median_policy=float(np.median(ours)),
                         median_best_bot=float(np.median(bots.max(1))),
                         first=int(board['first'].sum()), tied_first=int(board['tied_first'].sum()),
                         top_three=int(board['top_three'].sum()), within_three_or_ahead=int((gap <= 3).sum())))
    return rows


def branch_usage(records, confidence, threshold):
    """Observe the visual handoff before the action, never across a respawn."""
    local = confidence > threshold
    visible = records[..., 0] > 0
    kills, deaths = records[..., 3], records[..., 4]

    def percent(mask, weights):
        total = weights.sum()
        return round(float(100*weights[mask].sum()/total), 2) if total else None

    # Each row covers up to four game ticks. Include the current observation
    # and the last seven decisions within this life (up to half a second).
    recent = np.stack((local, visible), axis=2)
    for _ in range(7):
        recent[1:] |= recent[:-1] & (deaths[:-1, :, None] == 0)
    any_local, any_visible = recent.transpose(2, 0, 1)
    return dict(local_decision_pct=round(float(100*local.mean()), 2),
                local_at_kill_pct=percent(local, kills),
                local_when_visible_pct=percent(local, visible),
                deaths_no_recent_contact_or_local_pct=percent(~(any_local | any_visible), deaths),
                deaths_recent_contact_without_local_pct=percent(any_visible & ~any_local, deaths))


def streaks(kills, deaths):
    """Include the final, unfinished life. Credit a last-frame score before clearing."""
    streak = np.zeros(kills.shape[1])
    best = streak.copy()
    scored = streak.copy()
    for k, d in zip(kills, deaths):
        scored += (streak == 0) & (k > 0)
        streak += k
        best = np.maximum(best, streak)
        streak[d > 0] = 0
    return best, scored


def camera_stats(v, valid, pairs):
    speed = np.linalg.norm(v, axis=-1)[valid]
    changes = np.linalg.norm(np.diff(v, axis=0), axis=-1)[pairs]
    return dict(speed=quantiles(speed), change=quantiles(changes),
                over6_per_1000=round(float((changes > 6).mean()*1000), 3))


def camera(c, r):
    # [T,N,4,2] => [4T,N,2]. Mask partial deaths and inter-life jumps.
    v = c.transpose(0, 2, 1, 3).reshape(-1, c.shape[1], 2)
    valid = (np.arange(4)[None, :, None] < r[:, None, :, 5]).reshape(-1, c.shape[1])
    pairs = valid[:-1] & valid[1:]
    pairs[3::4] &= r[:-1, :, 4] == 0
    return camera_stats(v, valid, pairs)


def human_stats(split):
    with np.load(HUMAN) as src:
        v = src[split+'_mouse'].transpose(1, 0, 2)
        valid = np.ones(v.shape[:2], dtype=bool)
        return camera_stats(v, valid, valid[:-1]), distribution(src[split])


def audit(name, support, human, split):
    root = ROOT/name
    cfg = json.loads((root/'run.json').read_text())
    if not (cfg['solo'] and cfg['duration'] == 60 and cfg['camera_trace']):
        raise ValueError('expected full solo matches with --camera-trace')
    scores, poses, controls, signals, meta = [], [], [], [], []
    periods, leaders, snapshots = [], [], []
    for seed in cfg['seeds']:
        with np.load(root/f'{seed}.npz') as raw:
            r = raw['records']
            if len(r) != 960 or (raw['outcome'][:, 4] != 3840).any():
                raise ValueError('partial rollout')
            meta.append(ffa_counts(raw['eliminations'], raw['outcome'], r, 1, periods=periods,
                                   leaders=leaders, snapshots=snapshots))
            scores.append(r)
            poses.append(raw['positions'])
            controls.append(raw['camera'])
            signals.append(raw['signals'])
    rec, pos, cam, sig = [np.concatenate(z, 1) for z in (scores, poses, controls, signals)]
    supported, novel = progress(pos, rec, support)
    distinct = distinct_destinations(pos, novel)
    best, scored = life_scores(rec)
    bot_k, bot_d = [np.concatenate(z, 1) for z in zip(*leaders)]
    bot_best, bot_scored = streaks(bot_k, bot_d)
    paths = sequences(pos, rec, novel)
    idle = inactive(rec, pos)
    f, valid = windows(pos, rec, sig[..., 3])
    selected = f[valid]
    moving = selected[selected[:, 0] > 16]
    hist = distribution(histogram(selected))
    diff = np.abs(hist-human).sum()*.5
    good = rec[:-1, :, 4] == 0
    actual = (np.diff(pos[:, :, 3:5], axis=0)+180)%360-180
    frame = np.linalg.norm(actual[good], axis=-1)
    # A two-second displacement check independent of the reward bins.
    keep = totals(rec[:-1, :, 4], 32) == 0
    net = np.linalg.norm(pos[32:, :, :2]-pos[:-32, :, :2], axis=-1)[keep]
    n = rec.shape[1]
    quarters = np.concatenate(periods, 1).mean(1)
    row = dict(matches=n, reference=split, yaw_pitch_per_frame=quantiles(frame),
               final_best_bot=dict(kills=round(float(bot_k.sum()/n), 2), deaths=round(float(bot_d.sum()/n), 2),
                                   best_streak=round(float(bot_best.mean()), 2),
                                   scoring_lives=round(float(bot_scored.mean()), 2),
                                   repeat_kills=round(float((bot_k.sum()-bot_scored.sum())/n), 2)),
               kills_by_quarter=dict(zip(('policy', 'average_bot', 'final_best_bot'), quarters.T.round(3).tolist())),
               standings_by_quarter=live_standings(snapshots),
               branch_usage=branch_usage(rec, sig[..., 0], cfg['threshold']),
               score_percentiles=quantiles(rec[..., 3].sum(0)),
               camera=camera(cam, rec), kills=int(rec[..., 3].sum()), deaths=int(rec[..., 4].sum()),
               mean_rank=round(sum(z['rank_sum'] for z in meta)/n, 2),
               new_cells=round(float(novel.sum()/n), 2),
               best_streak=round(float(best.mean()), 2),
               scoring_lives=round(float(scored.mean()), 2),
               repeat_kills=round(float((rec[..., 3].sum()-scored.sum())/n), 2),
               distinct_cells=round(float(distinct.mean()), 2),
               low_coverage_p10=round(float(np.percentile(distinct, 10)), 2),
               supported_cells=round(float((supported > 0).sum()/n), 2),
               supported_routes=round(float((paths > 0).sum()/n), 2),
               route_credit=round(float(supported.sum()/n), 2),
               idle_pct=round(float(idle[:, 0].mean()), 2),
               pauses_10s=int((idle[:, 1] >= 10).sum()), travel_2s=round(float(net.mean()), 2),
               moving_pct=round(100*len(moving)/len(selected), 2),
               median_moving=np.median(moving, axis=0).round(3).tolist(),
               movement_tv=round(float(diff), 4))
    (root/f'behavior_{split}.json').write_text(json.dumps(row, indent=2, allow_nan=False))
    print(name, row['kills'], row['deaths'], row['mean_rank'], row['new_cells'], row['supported_routes'],
          row['route_credit'], row['idle_pct'], row['pauses_10s'], row['travel_2s'], row['movement_tv'],
          row['camera']['change'], row['camera']['over6_per_1000'], row['median_moving'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('names', nargs='+')
    p.add_argument('--split', choices=['train','dev'], default='train')
    args = p.parse_args()
    if not all(name.isidentifier() for name in args.names):
        p.error('supply simple run identifiers')
    human, hist = human_stats(args.split)
    print('human', human)
    support = load_routes()
    for name in args.names:
        audit(name, support, hist, args.split)
