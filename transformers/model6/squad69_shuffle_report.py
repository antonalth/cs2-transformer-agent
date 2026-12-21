"""Paired Dust II team DM comparisons for normal, zeroed and shuffled plans."""
import argparse
import json
from pathlib import Path

import numpy as np

from .rl_dm_routes import ROUTES, cell, chains
from .rl_squad65_report import match
from .mixed import native_labels
from .team_env import contacts


def windows(z, valid, steps):
    """Sample every second, accepting only continuous movement within one life."""
    starts = np.lib.stride_tricks.sliding_window_view(valid, steps, axis=1)
    seats, t = np.where(starts[:, ::16].all(-1))
    return z[seats[:, None], t[:, None] * 16 + np.arange(steps + 1)]


def stalls(one):
    """Same input and travel test on simulated and recorded one-second windows."""
    xy, keys = one[..., :2], one[:, :-1, -2:]
    drive = (keys > 0).any(-1).sum(-1) >= 12
    still = np.linalg.norm(np.diff(xy, axis=1), axis=-1).sum(1) < 24
    return drive, still


def demo_reference():
    """Same 16 Hz keys and trajectory definitions, but human competitive rounds."""
    rows = json.loads(Path('/seven/index.json').read_text())
    with np.load(ROUTES) as source:
        known = source['chains'][source['counts'] >= 3]
        used = set(source['series'])
    results = []
    for row in rows:
        if row['map'] != 'de_dust2' or row['split'] != 'test':
            continue
        assert row['series'] not in used
        with np.load(Path('/archive/scenes') / row['file']) as data:
            ids, ticks = data['steamid'], data['tick']
            pose = data['players'].reshape(-1, 10, 9)
            live = data['valid'].all(-1) & (pose[..., 7] > 0) & (ids != 0)
            same = (np.diff(ticks) == 4) & (np.diff(data['round']) == 0)
        flags = native_labels(Path('/seven/native'), row['sha'], ticks, ids)[1][..., 0]
        keys = np.stack(((flags >> 9) & 3, (flags >> 3) & 3), -1).astype('f')
        xy = pose[..., :2].astype('f')
        valid = same[:, None] & live[:-1] & live[1:] & (ids[:-1] == ids[1:])
        valid &= (pose[:-1, :, 6] == pose[1:, :, 6]) & (np.linalg.norm(np.diff(xy, axis=0), axis=-1) <= 32)
        eligible = (keys < 3).all(-1)
        kp = valid & eligible[:-1] & eligible[1:]
        tri = kp[1:] & kp[:-1]
        switch = (keys[1:] != keys[:-1]).any(-1)
        back = switch[:-1] & (keys[2:] == keys[:-2]).all(-1)
        _, _, routes = chains(cell(np.where(live[..., None], xy, 0.)), valid)
        one = windows(np.concatenate((xy, keys), -1).transpose(1, 0, 2), kp.T, 16)
        drive, still = stalls(one)
        out = dict(key_reverts_s=(16*(tri & back).sum(), tri.sum()),
                   key_changes_s=(16*(kp & switch).sum(), kp.sum()),
                   forward_only_pct=(100*(live & (keys[..., 0] == 0) & (keys[..., 1] == 1)).sum(),
                                     (live & eligible).sum()),
                   blocked_1s_pct=(100*(drive & still).sum(), len(one)),
                   blocked_while_driving_pct=(100*(drive & still).sum(), drive.sum()),
                   demo_route_pct=(100*np.isin(routes, known).sum(), len(routes)))
        for sec in (4, 8):
            seq = windows(xy.transpose(1, 0, 2), valid.T, sec * 16)
            length = np.linalg.norm(np.diff(seq, axis=1), axis=-1).sum(1)
            direct = np.linalg.norm(seq[:, -1] - seq[:, 0], axis=-1)
            moving = length >= sec * 32
            eff = direct[moving] / length[moving]
            out[f'{sec}s_progress'] = direct.sum(), len(seq)
            out[f'{sec}s_retrace_pct'] = 100*(eff < .25).sum(), len(eff)
            out[f'{sec}s_efficiency_pct'] = 100*eff.sum(), len(eff)
        results.append(out)
    total = {k: np.sum([row[k] for row in results], axis=0, dtype=float) for k in results[0]}
    return dict(demos=len(results), driving_windows=int(total['blocked_while_driving_pct'][1]),
                **{k: float(a/b) for k, (a, b) in total.items()})


def world(z, known, openings):
    motion, game = match(z, 'dm')
    metrics = {}

    def add(key, num, den=1, scale=1):
        metrics[key] = (float(num) * scale, float(den))

    for key in ('kills', 'deaths', 'win'):
        add(key, game[key])
    add('kd', game['kills'], game['deaths'])
    add('damage_min', game['damage'], game['seconds'], 60)
    encounters = contacts(z[..., 7:13].transpose(1, 0, 2))
    add('sightings_min', encounters['sightings'], game['seconds'], 60)
    add('exchanges_min', encounters['exchanges'], game['seconds'], 60)
    add('kills_per_100_exchanges', game['kills'], encounters['exchanges'], 100)
    add('key_reverts_s', motion['reverts'], motion['triples'], 16)
    add('key_changes_s', motion['changes'], motion['keypairs'], 16)
    add('camera_deg_s', motion['camera'], motion['pairs'], 16)
    add('camera_step_change', motion['accel'], motion['jerk_samples'])
    add('snaps_min', motion['spin'], motion['pairs'], 960)
    add('speed', motion['distance'], motion['pairs'], 16)
    add('stopped_pct', motion['stopped'], motion['pairs'], 100)
    add('team_spacing', motion['spacing'], motion['near'])
    add('cluster_pct', motion['cluster'], motion['near'], 100)
    add('sight_pct', (z[..., 7] > 0).sum(), (z[..., 12] > 0).sum(), 100)

    alive = z[..., 12] > 0
    valid = alive[:, :-1] & alive[:, 1:] & (z[:, 1:, 17] == 0)
    dist = np.linalg.norm(np.diff(z[..., :2], axis=1), axis=-1)
    assert (dist[valid] < 32).all(), 'possible respawn jump'
    quiet = alive & (z[..., 7:10] == 0).all(-1)
    quiet_pair = valid & quiet[:, :-1] & quiet[:, 1:]
    keys = z[..., 5:7]
    changed = (keys[:, 1:] != keys[:, :-1]).any(-1)
    reversal = changed[:, :-1] & (keys[:, 2:] == keys[:, :-2]).all(-1)
    q3 = quiet_pair[:, 1:] & quiet_pair[:, :-1]
    add('quiet_key_reverts_s', (q3 & reversal).sum(), q3.sum(), 16)
    add('quiet_key_changes_s', (quiet_pair & changed).sum(), quiet_pair.sum(), 16)
    angle = np.linalg.norm((np.diff(z[..., 3:5], axis=1) + 180) % 360 - 180, axis=-1)
    add('quiet_camera_deg_s', angle[quiet_pair].sum(), quiet_pair.sum(), 16)
    forward = (keys[..., 0] == 0) & (keys[..., 1] == 1)
    add('forward_only_pct', (forward & alive).sum(), alive.sum(), 100)
    add('quiet_forward_only_pct', (forward & quiet).sum(), quiet.sum(), 100)
    for seconds, seats in openings.items():
        # Compare exactly the same seats if all arms survive this entire window.
        xy = z[seats, :seconds * 16 + 1, :2]
        net = np.linalg.norm(xy[:, -1] - xy[:, 0], axis=-1)
        path = np.linalg.norm(np.diff(xy, axis=1), axis=-1).sum(1)
        add(f'opening_{seconds}s_progress', net.sum(), len(net))
        add(f'opening_{seconds}s_walked', path.sum(), len(path))

    grid = cell(z[..., :2]).T
    for prefix, pairs in (('', valid), ('quiet_', quiet_pair)):
        _, _, routes = chains(grid, pairs.T)
        supported = np.isin(routes, known).sum()
        add(prefix+'demo_route_pct', supported, len(routes), 100)
        add(prefix+'demo_routes_min', supported, pairs.sum(), 960)
        add(prefix+'routes_min', len(routes), pairs.sum(), 960)
        add(prefix+'routes', len(routes))

        one = windows(z[..., :7], pairs, 16)
        held, stationary = stalls(one)
        pushing_forward = ((one[:, :-1, 5] == 0) & (one[:, :-1, 6] == 1)).sum(-1) >= 12
        add(prefix+'blocked_forward_1s_pct', (stationary & pushing_forward).sum(), len(one), 100)
        add(prefix+'still_1s_pct', stationary.sum(), len(one), 100)
        add(prefix+'blocked_1s_pct', (stationary & held).sum(), len(one), 100)
        add(prefix+'blocked_while_driving_pct', (stationary & held).sum(), held.sum(), 100)
        add(prefix+'driving_pct', held.sum(), len(one), 100)
        two = windows(z, pairs, 32)
        pushing = (two[:, :-1, 5:7] > 0).any(-1).sum(-1) >= 24
        little = np.linalg.norm(np.diff(two[..., :2], axis=1), axis=-1).sum(1) < 48
        add(prefix+'blocked_2s_pct', (little & pushing).sum(), len(two), 100)

        for seconds in (4, 8):
            sequence = windows(z[..., :7], pairs, seconds * 16)
            seq = sequence[..., :2]
            length = np.linalg.norm(np.diff(seq, axis=1), axis=-1).sum(1)
            direct = np.linalg.norm(seq[:, -1] - seq[:, 0], axis=-1)
            moving = length >= seconds * 32
            eff = direct[moving] / length[moving]
            cells = np.sort(cell(seq[:, :-1]), axis=1)
            count = 1 + (np.diff(cells, axis=1) != 0).sum(1)
            key = prefix + str(seconds) + 's_'
            add(key+'windows', len(seq))
            drive = (sequence[:, :-1, 5:7] > 0).any(-1).sum(-1) >= seconds*12
            add(key+'blocked_pct', (drive & (length < 24*seconds)).sum(), len(seq), 100)
            add(key+'coverage', count.sum(), len(seq))
            add(key+'progress', direct.sum(), len(seq))
            add(key+'walked', length.sum(), len(seq))
            add(key+'moving_pct', moving.sum(), len(seq), 100)
            add(key+'efficiency_pct', eff.sum(), len(eff), 100)
            add(key+'retrace_pct', (eff < .25).sum(), len(eff), 100)
            if not prefix and seconds == 4:
                np.testing.assert_allclose(eff.sum(), motion['efficiency'], rtol=1e-5)
                assert count.sum() == motion['coverage']
    return metrics


def load_runs(root, out, tag, modes):
    traces, starts, audits = {}, {}, []
    for mode in modes:
        blocks = []
        folder = out if mode == 'shuffled' else root / 'matches'
        suffix = {'normal': '', 'disabled': '_no_plan', 'shuffled': '_shuffled'}[mode]
        for i in range(4):
            with np.load(folder / f'{tag}{suffix}_dm_{i}.npz') as saved:
                initial, z = saved['start'], saved['trace']
                info = json.loads(str(saved['info']))
                assert info['kind'] == 'dm' and info['seed'] == 696000 + 10*i
                assert z.shape == (6, 5, 960, 18) and np.isfinite(z).all()
                assert (z[..., 13].sum(2) == 1).all()
                assert z[..., 10].sum() == info['kills'] and z[..., 11].sum() == info['deaths']
                np.testing.assert_array_equal(starts.setdefault(i, initial), initial)
                if mode == 'shuffled':
                    audits.append(saved['audit'].sum((0, 1, 2)))
                blocks.append(z)
        traces[mode] = np.concatenate(blocks)
        np.testing.assert_array_equal(traces[mode][:, :, 0], traces['normal'][:, :, 0])
    assert len(np.unique(np.concatenate(list(starts.values())), axis=0)) == 24
    return traces, audits


def summarize(traces, audits):
    with np.load(ROUTES) as source:
        known = source['chains'][source['counts'] >= 3]
        assert int(source['size']) == 192
        demos = len(source['sources'])
    report = dict(worlds=24, seconds=60, controlled_players=5, route_demos=demos,
                  bootstrap_draws=20000, bootstrap_seed=6920, scores={}, differences={}, per_match={})
    if audits:
        ready, eligible, sent, flipped, errors = map(int, np.sum(audits, axis=0))
        assert eligible == sent and errors == 0
        report['audit'] = dict(ready=ready, eligible=eligible, swapped=sent,
                               greedy_move_changed=flipped, errors=errors,
                               greedy_move_flip_pct=100*flipped/sent)
    rng = np.random.default_rng(6920)
    # All five players and all overlapping windows stay in the same match.
    draws = rng.integers(24, size=(20000, 24))
    weights = np.array([np.bincount(d, minlength=24) for d in draws], dtype=float)
    sample = {}
    common = np.logical_and.reduce([(z[..., 12] > 0) & (z[..., 17] == 0)
                                    for z in traces.values()])
    openings = {s: common[:, :, 1:s*16+1].all(-1) for s in (2, 4, 8)}
    report['matched_opening_seats'] = {s: int(v.sum()) for s, v in openings.items()}
    for name, trace in traces.items():
        rows = [world(z, known, {s: v[i] for s, v in openings.items()}) for i, z in enumerate(trace)]
        report['per_match'][name] = rows
        scores = report['scores'][name] = {}
        sample[name] = {}
        for k in rows[0]:
            a = np.array([r[k] for r in rows])
            n, d = (weights @ a).T
            if k in ('kills', 'deaths', 'win', 'routes', 'quiet_routes') or k.endswith('_windows'):
                scores[k] = int(a[:, 0].sum())
                sample[name][k] = n
            else:
                num, den = a.sum(0)
                assert (d > 0).all()
                scores[k] = float(num/den)
                sample[name][k] = n / d
        print(name, {k:round(v, 3) for k, v in scores.items()})
    for other in list(traces)[1:]:
        diff = report['differences']['normal_minus_'+other] = {}
        for k, value in report['scores']['normal'].items():
            delta = sample['normal'][k] - sample[other][k]
            diff[k] = dict(delta=value - report['scores'][other][k],
                           ci95=np.quantile(delta, [.025, .975]).tolist())
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--tag', default='bc010')
    parser.add_argument('--baseline-only', action='store_true')
    parser.add_argument('--reference-only', action='store_true')
    args = parser.parse_args()
    if args.reference_only:
        reference = demo_reference()
        print(reference)
        (args.out / 'human.json').write_text(json.dumps(reference, indent=2, allow_nan=False)+'\n')
        raise SystemExit
    modes = ['normal', 'disabled']
    if not args.baseline_only:
        modes.append('shuffled')
    result = summarize(*load_runs(args.root, args.out, args.tag, modes))
    result['tag'] = args.tag
    if (args.out / 'human.json').is_file():
        result['human_dust2'] = json.loads((args.out / 'human.json').read_text())
    if not args.baseline_only:
        (args.out / f'{args.tag}_report.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
