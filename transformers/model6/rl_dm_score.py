"""Matched TDM or free-for-all visual evaluations with per-life movement and exposure metrics."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .decoder import Decoder
from .dm_local import Calibration, Local, LocalActor
from .dm_steering import Steering, SteeredDecoder
from .rl_dm_cache import environment, limit
from .rl_dm_report import aggregate
from .rl_encounters import evaluate
from .rl_pilot import ASSET, OUT, Renderer
from .rl_suite import digest
from .round_policy import DECODER, checkpoint_path
from .team_env import TEAM_BUILD, DM_BUILD
from .team_policy import Network, Actor


def standings(own, bots):
    """Per-world scoreboard by eliminations. Give equal scores their midrank."""
    own = np.asarray(own, dtype=np.int64).reshape(-1, 1)
    bots = np.asarray(bots, dtype=np.int64)
    ahead = (bots > own).sum(1)
    ties = (bots == own).sum(1)
    gap = bots.max(1)-own[:, 0]
    return dict(rank=1+ahead+.5*ties, leader_gap=gap, first=gap < 0,
                tied_first=gap == 0, top_three=ahead+ties < 3)


def movement(pos, rec):
    """Use complete within-life intervals. Never count respawn displacement or turning."""
    traveled = turn = pairs = 0
    windows = []
    quiet = []
    for seat in range(pos.shape[1]):
        cuts = np.flatnonzero(rec[:, seat, 4]) + 1
        for life, events in zip(np.split(pos[:, seat], cuts), np.split(rec[:, seat], cuts)):
            if len(life) < 2:
                continue
            delta = np.diff(life, axis=0)
            path = np.linalg.norm(delta[:, :2], axis=-1)
            yaw = np.abs((delta[:, 3]+180)%360-180)
            turn += float(yaw.sum())
            traveled += float(path.sum())
            pairs += len(delta)
            for start in range(0, len(life)-16, 16):
                net = np.linalg.norm(life[start+16, :2]-life[start, :2])
                walked = path[start:start+16].sum()
                windows.append((net, walked, yaw[start:start+16].sum()))
            # Separate pauses during fights from time spent stuck while navigating.
            for start in range(0, len(life)-48, 16):
                if events[start:start+49, :3].any():
                    continue
                span = life[start:start+49, :2]-life[start, :2]
                quiet.append((np.linalg.norm(span, axis=-1).max(), yaw[start:start+48].sum()))
    if not windows:
        return dict(windows=0)
    net, walked, yaw = np.array(windows).T
    return dict(windows=len(net), speed=round(traveled*16/pairs, 2), yaw_per_s=round(turn*16/pairs, 2),
                quiet_windows=len(quiet),
                quiet_stuck_pct=round(100*float((np.array(quiet)[:, 0]<32).mean()), 2) if quiet else None,
                quiet_spin_pct=round(100*float((np.array(quiet)[:, 1]>360).mean()), 2) if quiet else None,
                displacement_per_s=round(float(net.mean()), 2),
                stalled_pct=round(100*float((net < 10).mean()), 2),
                efficiency=round(float(net.sum()/max(1., walked.sum())), 3),
                turn_over_180_pct=round(100*float((yaw > 180).mean()), 2))


def scoring_periods(kills, learned, periods=4, *, snapshots=None):
    """Track the same final leading bot throughout each game, even before it leads."""
    worlds = kills.shape[1]
    each = kills.reshape(periods, -1, *kills.shape[1:]).sum(1)
    bot = each[:, ~learned].reshape(periods, worlds, -1)
    if snapshots is not None:
        # Column zero is always the policy. Keep every competing score, since
        # the current leader and the eventual winner are often different bots.
        snapshots.append(np.concatenate((each[:, learned, None], bot), axis=2).cumsum(0))
    leader = bot.sum(0).argmax(1)
    return np.stack((each[:, learned], bot.mean(2), bot[:, np.arange(worlds), leader]), axis=-1)


def ffa_counts(eliminations, end, data, seats, *, boards=None, periods=None, leaders=None, snapshots=None):
    """Partition FFA events by controller. Victim slots store attacker id + 1."""
    worlds = len(end)//seats
    players = eliminations.shape[-1]
    if (eliminations.shape != (len(data), worlds, players)
            or ((eliminations > players) & (eliminations != 31)).any()
            or (seats > 1 and players != 2*seats) or players <= seats):
        raise ValueError('bad FFA attribution')
    learned = np.zeros((worlds, players), dtype=bool)
    learned[np.arange(worlds)[:, None], end[:, 6].astype(int).reshape(worlds, seats)] = True
    falls = eliminations == 31
    ids = end[:, 6].astype(int).reshape(worlds, seats)
    fall_deaths = int((falls & learned[None]).sum())
    observed = eliminations[:, np.arange(worlds)[:, None], ids].reshape(len(data), -1)
    if not np.array_equal(observed > 0, data[..., 4] > 0):
        raise ValueError('FFA totals disagree with policy events at a death')
    t, w, victim = np.nonzero((eliminations != 0) & ~falls)
    attacker = eliminations[t, w, victim].astype(int)-1
    a, v = learned[w, attacker], learned[w, victim]
    credited = attacker != victim
    kills = np.zeros_like(eliminations)
    np.add.at(kills, (t[credited], w[credited], attacker[credited]), 1)
    model_kills = kills[:, np.arange(worlds)[:, None], ids].reshape(len(data), -1)
    if not np.array_equal(model_kills, data[..., 3]):
        raise ValueError('FFA totals disagree with policy events at a kill')
    totals = dict(vs_native_kills=int((a & ~v).sum()), vs_native_deaths=int((~a & v).sum()),
                  policy_vs_policy=int((a & v & credited).sum()),
                  native_vs_native=int((~a & ~v & credited).sum()), suicides=int((~credited).sum()),
                  policy_falls=fall_deaths, native_falls=int(falls.sum())-fall_deaths,
                  same_appearance=int(((attacker%2 == victim%2) & credited).sum()))
    if seats == 1:
        if periods is not None or snapshots is not None:
            parts = scoring_periods(kills, learned, snapshots=snapshots)
            if periods is not None:
                periods.append(parts)
        # A tie for 2nd and 3rd place earns 2.5. Keep sums additive across batches.
        score = kills.sum(0)
        bot = score[~learned].reshape(worlds, players-1)
        if leaders is not None:
            # Match the first maximum in scoring_periods even on a tied scoreboard.
            world = np.arange(worlds)
            leader = np.where(learned, -1, score.astype(int)).argmax(1)
            leaders.append((kills[:, world, leader], eliminations[:, world, leader] > 0))
        own = score[learned, None]
        board = standings(own, bot)
        if boards is not None:
            boards.append(board)
        totals.update(worlds=worlds, rank_sum=float(board['rank'].sum()), bot_kills=int(bot.sum()),
                      first=int(board['first'].sum()), tied_first=int(board['tied_first'].sum()),
                      top_three=int(board['top_three'].sum()), gap_sum=int(board['leader_gap'].sum()),
                      best_bot_sum=int(bot.max(1).sum()),
                      above_median=int((own[:, 0] > np.median(bot, axis=1)).sum()),
                      zero_kills=int((own == 0).sum()))
    return totals


def summarize(root, tags, seats=12, duration=60):
    records, positions, areas, worlds = [], [], [], []
    counts = []
    for tag in tags:
        with np.load(root/f'{tag}.npz', allow_pickle=False) as z:
            data, poses, coverage = z['records'], z['positions'], z['new_areas']
            end = z['outcome']
            if 'eliminations' in z:
                counts.append(ffa_counts(z['eliminations'], end, data, seats))
        if not (np.isfinite(poses).all() and np.isfinite(data).all()
                and (end[:, 1] == int(duration == 60)).all()
                and (end[:, 4] == duration*64).all()
                and len(data) == duration*16 and (data[..., 5] > 0).all()):
            raise RuntimeError('invalid match')
        records.append(data)
        areas.append(coverage)
        positions.append(poses)
        for j in range(0, len(end), seats):
            row = data[:, j:j+seats].sum((0, 1))
            worlds.append(dict(batch=tag, lane=j//seats, side=int(end[j, 5]), damage=int(row[1]),
                               kills=int(row[3]), deaths=int(row[4])))
    metrics = aggregate(records, areas)
    if counts:
        assert len(counts) == len(tags)
        metrics['ffa'] = {key: sum(c[key] for c in counts) for key in counts[0]}
    metrics.update(movement(np.concatenate(positions, 1), np.concatenate(records, 1)), worlds=worlds)
    (root/'score.json').write_text(json.dumps(metrics, indent=2, allow_nan=False))
    print('Summary', metrics)


def configure(args, root):
    """Resolve the measured policy once. Optionally bundle both sets of weights."""
    snapshot = torch.load(checkpoint_path(args.checkpoint), map_location='cpu', weights_only=True, mmap=True)
    saved = snapshot.get('dm', {})
    temporal = saved.get('temporal_head')
    if args.temporal:
        path = checkpoint_path(args.temporal)
        fitted = torch.load(path, map_location='cpu', weights_only=True)
        if fitted['checkpoint_hash'] != digest(checkpoint_path(args.checkpoint)):
            raise ValueError('temporal policy was trained with a different parent')
        temporal = fitted['temporal_head']
        args.temporal_hash = digest(path)
    if args.gain is None:
        args.gain = saved.get('gain', 1.)
    if args.travel_camera is None:
        args.travel_camera = saved.get('travel_camera', 1.)
    if not 0 <= args.travel_camera <= 1 or (temporal is None and args.travel_camera != 1):
        raise ValueError('travel camera scaling requires a temporal head and a weight in [0,1]')
    if not 0 <= args.gain <= 4 or (temporal is not None and (not args.solo or args.fit_data)):
        raise ValueError('invalid temporal evaluation mode')
    if args.memory != 'match' and (temporal is None or args.bundle):
        raise ValueError('memory ablations require a temporal head and are evaluation only')
    if args.probe and (temporal is None or args.memory != 'match' or args.duration != 60):
        raise ValueError('history probes require a full temporal evaluation')
    if args.gate is None:
        args.gate = saved.get('gate')
    if args.gate is not None and not np.isfinite(args.gate).all():
        raise ValueError('nonfinite gate')
    if args.adapt is None:
        args.adapt = saved.get('adapt')
    if args.gate is not None and args.adapt is None:
        args.adapt = [0.]*Calibration.width
    if args.adapt is not None:
        if len(args.adapt) not in (4, 8, Calibration.width) or not np.isfinite(args.adapt).all():
            raise ValueError('invalid adapter')
        args.adapt = list(args.adapt) + [0.]*(Calibration.width-len(args.adapt))
    for key in vars(Steering()):
        if getattr(args, key, None) is None:
            setattr(args, key, saved.get('steering', {}).get(key, 0.))
    steering = Steering(**{key: getattr(args, key) for key in vars(Steering())})
    if args.sample is None:
        args.sample = saved.get('sample', False)
    if args.threshold is None:
        args.threshold = saved.get('threshold', 0.)
    if args.focus is None:
        args.focus = saved.get('focus', 0.)
    if not 0 <= args.focus <= 10:
        raise ValueError('invalid spatial preference')
    if args.temp is None:
        args.temp = saved.get('temp', DECODER.temp)
    if args.sigma is None:
        args.sigma = saved.get('sigma', DECODER.sigma)
    if args.local_temp is None:
        args.local_temp = saved.get('local_temp', args.temp)
    if args.sample and not (0 < args.local_temp <= 10):
        raise ValueError('sampling requires a positive local temperature')
    state = saved.get('local')
    if args.local:
        state = torch.load(checkpoint_path(args.local), map_location='cpu', weights_only=True)
        parent = state['args']['checkpoint']
        if not state['args'].get('pixels') and args.checkpoint != parent:
            original = torch.load(checkpoint_path(parent), map_location='cpu', weights_only=True, mmap=True)
            if not all(torch.equal(value, original['vision'][key]) for key, value in snapshot['vision'].items()):
                raise ValueError('readout fitted on a different encoder')
    if (steering != Steering() or args.adapt is not None or temporal is not None or args.focus) and state is None:
        raise ValueError('steering requires the visual DM readout')
    if args.bundle:
        snapshot['dm'] = dict(saved, local=state, threshold=args.threshold, sample=args.sample,
                              temp=args.temp, sigma=args.sigma, local_temp=args.local_temp,
                              base=args.checkpoint, source=args.local, steering=vars(steering),
                              adapt=args.adapt, gate=args.gate, temporal_head=temporal, gain=args.gain,
                              travel_camera=args.travel_camera, focus=args.focus)
        torch.save(snapshot, root/'bundle.tmp')
        (root/'bundle.tmp').replace(root/f"{snapshot['decisions']}.pt")
    return state, temporal


def make_actor(net, rgb, state, args, calibration=None, *, record=False):
    if (getattr(args, 'temporal_head', None) or {}).get('scope_temp') is not None:
        record = True
    if state is None:
        return Actor(net, rgb)
    local = Local(state['args'].get('context', False), state['args'].get('pixels', False))
    local = local.cuda().eval().requires_grad_(False)
    local.load_state_dict(state['head'])
    scale = args.temp/args.local_temp if args.sample else 1.
    if calibration is None and args.adapt is not None:
        calibration = Calibration(torch.tensor([args.adapt], device=rgb.device), args.gate)
    return LocalActor(net, rgb, local, args.threshold, scale, calibration, getattr(args, 'focus', 0.), record)


def make_steering(actor, decoder, settings, temporal, args):
    """Run the exact deployed decoder during both frozen scoring and policy search."""
    if settings == Steering() and temporal is None:
        return None
    steer = SteeredDecoder(settings, decoder, actor.rgb, args.threshold)
    if temporal is not None:
        from .dm_temporal import TemporalDecoder, TemporalHead
        head = TemporalHead.load(temporal).to(actor.rgb.device).eval().requires_grad_(False)
        steer = TemporalDecoder(actor, steer, head, args.gain, getattr(args, 'memory', 'match'),
                                getattr(args, 'probe', False), getattr(args, 'travel_camera', 1.))
    return steer


class Capture:
    """Fixed cameras in the first batch. An explicit lane can replay a recorded result."""
    def __init__(self, duration, seats, camera=0):
        self.seats = seats
        self.camera = camera
        self.frames = torch.empty(duration*16, 3, 240, 320, 3, dtype=torch.uint8, pin_memory=True)
        self.actions, self.events = [], []

    def __call__(self, tick, rgb, controls, event):
        self.frames[tick].copy_(rgb[self.camera:self.camera+3], non_blocking=True)
        self.actions.append(controls[:self.seats].clone())
        self.events.append(event[:self.seats].clone())

    def save(self, root, meta):
        from .rl_record import write_capture
        path = OUT/'video'/meta['name']
        path.mkdir(exist_ok=False, parents=True)
        seed = meta['seeds'][0]
        with np.load(root/f'{seed}.npz', allow_pickle=False) as z:
            data = z['records'][:, :self.seats]
        info = dict(meta, seed=seed, dm=True, team_size=self.seats, cameras=list(range(self.camera, self.camera+3)),
                    frames=len(data), seconds=meta['duration'], difficulty=meta['level'],
                    title='DUST II   /   '+('FFA' if meta['ffa'] else 'LOCAL' if meta['local'] else 'BASE'),
                    kills=data[..., 3].sum(0).astype(int).tolist(),
                    deaths=data[..., 4].sum(0).astype(int).tolist())
        actions, events = [torch.stack(t).cpu().numpy() for t in (self.actions, self.events)]
        np.testing.assert_array_equal(events[..., 0], data[..., 5])
        write_capture(path, self.frames.numpy(), data, actions, events, info)


@torch.no_grad()
def main(args, *, capture=None):
    limit(3400)
    root = OUT/'persistent'/args.name
    root.mkdir(exist_ok=False)
    state, temporal = configure(args, root)
    if args.fit_data:
        if state is None or not args.solo:
            raise ValueError('fit data requires solo DM and both visual heads')
        (Path('/cache')/args.name).mkdir(exist_ok=False)
    meta = dict(**vars(args), checkpoint_hash=digest(checkpoint_path(args.checkpoint)))
    lib = DM_BUILD/'libffa.so' if args.ffa else TEAM_BUILD/'libeval_sim.so'
    meta['simulator_hash'] = digest(lib)
    if args.local:
        meta['local_hash'] = digest(checkpoint_path(args.local))
    (root/'run.json').write_text(json.dumps(meta, indent=2))
    net = Network(args.checkpoint).requires_grad_(False)
    decoder = Decoder(temp=args.temp, sigma=args.sigma, hold=DECODER.hold) if args.sample else Decoder(temp=0., sigma=0.)
    seats = 1 if args.solo else args.players//2
    if args.video:
        capture = Capture(args.duration, max(args.camera+3, seats), args.camera)
    with Renderer(TEAM_BUILD/'libeval.so', ASSET, 'de_dust2', seats*args.worlds, backend='optix') as renderer:
        env = environment(renderer, args.worlds, args.ffa, args.players//2, args.solo, args.level)
        if args.packed:
            env.step_worlds = env.lib.m62_step
        actor = make_actor(net, env.rgb, state, args, record=bool((temporal or {}).get('scope_temp')))
        settings = Steering(**{key: getattr(args, key) for key in vars(Steering())})
        steer = make_steering(actor, decoder, settings, temporal, args)
        for seed in args.seeds:
            if temporal is not None:
                steer.reset_match()
            for value in actor.cache:
                value.zero_()
            evaluate(env, actor, seed, root, str(seed), duration=args.duration, decoder=decoder, trace=True,
                     capture=capture if seed == args.seeds[0] else None, camera_trace=args.camera_trace,
                     steering=steer, fit_path=Path('/cache')/args.name/f'{seed}.pt' if args.fit_data else None)
            if args.probe:
                report = steer.probe_history()
                (root/f'{seed}-memory.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    summarize(root, list(map(str, args.seeds)), seats=seats, duration=args.duration)
    if capture is not None:
        capture.save(root, meta)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--temporal', help='load a small temporal policy fitted on this checkpoint')
    p.add_argument('--gain', type=float, help='temporal action gain, zero for parent parity checks')
    p.add_argument('--travel-camera', type=float, help='scale only the extra camera motion during navigation')
    p.add_argument('--memory', choices=('match', 'life', 'frame'), default='match',
                   help='evaluation ablation of the new recurrent state')
    p.add_argument('--probe', action='store_true', help='measure sensitivity to truncated GRU histories')
    p.add_argument('--local')
    p.add_argument('--threshold', type=float)
    p.add_argument('--focus', type=float, help='spatial preference among confident image patches')
    p.add_argument('--adapt', type=float, nargs='+')
    p.add_argument('--gate', type=float, nargs=2, metavar=('WALK', 'IGNORE'))
    p.add_argument('--temp', type=float)
    p.add_argument('--local-temp', type=float, help='optional separate temperature for the visual readout')
    p.add_argument('--sigma', type=float)
    p.add_argument('--worlds', type=int, default=4)
    p.add_argument('--duration', type=int, default=60, choices=range(2, 61))
    p.add_argument('--seeds', type=int, nargs='+', default=[733101])
    p.add_argument('--sample', action=argparse.BooleanOptionalAction)
    p.add_argument('--bundle', action='store_true', help='save the exact tested policy in one checkpoint')
    p.add_argument('--video', action='store_true')
    p.add_argument('--camera', type=int, default=0, help='first of three consecutive POVs, zero based')
    p.add_argument('--camera-trace', action='store_true', help='save 64 Hz camera deltas for motion checks')
    p.add_argument('--fit-data', action='store_true', help='cache frozen visual features for offline fitting')
    for key in vars(Steering()):
        p.add_argument('--'+key, type=float)
    p.add_argument('--ffa', action='store_true')
    p.add_argument('--level', default='medium', choices=('easy', 'medium', 'normal'))
    p.add_argument('--solo', action='store_true', help='one independent policy per FFA world')
    p.add_argument('--packed', action='store_true', help='benchmark the old eight-world CUDA block')
    p.add_argument('--players', type=int, default=24, choices=range(10, 31, 2))
    args = p.parse_args()
    if args.solo:
        args.ffa = True
    if args.camera and not (args.solo and args.video and 0 <= args.camera <= args.worlds-3):
        p.error('camera selection requires three consecutive solo POVs and --video')
    if not 1 <= args.worlds <= (60 if args.solo else 5) or (args.video and args.solo and args.worlds < 3):
        p.error('invalid rollout size or too few views for a recording')
    if not args.name.isidentifier() or len(set(args.seeds)) != len(args.seeds):
        p.error('supply a unique run identifier and different seeds')
    with torch.cuda.stream(torch.cuda.Stream()):
        main(args)
