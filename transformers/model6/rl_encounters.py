"""Measure density with the actual vision policy, including time without an encounter."""
import argparse
import json
import time

import numpy as np
import torch

from .rl_pilot import ASSET, Renderer, OUT
from .round_env import load_scenes
from .rl_density import spawn_stats, lives
from .round_policy import DECODER
from .team_env import TEAM_BUILD, TeamWorlds, activity, contacts
from .team_policy import Network, Actor
from .team_rewards import Visits

INITIAL = 'dust62_replay/500000'


@torch.no_grad()
def evaluate(e, actor, seed, root, tag, duration=60, *, decoder=DECODER, trace=False, capture=None,
             camera_trace=False, steering=None, fit_path=None, transfer=None):
    e.start(seed)
    actor.reset.fill_(True)
    rng = torch.Generator(device='cuda').manual_seed(seed+10000)
    records = []
    positions = []
    signals = []
    camera = []
    features = []
    eliminations = []
    visits = Visits(e.count, e.seats, e.rgb.device)
    coverage = []
    summary = torch.zeros_like(e.events)
    start = time.monotonic()
    for t in range(duration*16 if e.dm else 155*16+1):
        if transfer is not None:
            transfer.spawn(actor.reset)
        e.project()
        prior = e.select(e.scan(contact=True))
        if transfer is not None:
            transfer.view()
        else:
            e.view()
        if steering is not None:
            fresh = actor.reset.clone()
            u = steering(actor.controls(), rng, fresh, actor.confidence)
            if transfer is not None:
                u = transfer.execute(u, fresh)
        else:
            u = decoder(actor.controls(), rng)
        if camera_trace:
            camera.append(u[..., :2].clone())
        if fit_path is not None:
            features.append((actor.hidden.bfloat16().clone(), actor.point.clone(), u.clone()))
        if trace:
            positions.append(prior[..., :5].flatten(0, 1))
            if hasattr(actor, 'confidence'):
                # Keep only compact visual and input diagnostics. The CUDA graph
                # reuses the control buffers on its next invocation.
                signals.append(torch.stack((actor.confidence,
                                            u[:, 0, 2], u[:, 0, 3], u[:, 0, 9]), -1))
        event = e.play(u)
        if capture is not None:
            capture(t, e.rgb, u, event)
        rows = e.scan()
        if e.dm and e.ffa:
            eliminations.append(rows[:, :e.participants, 12].byte())
        after = e.select(rows)
        new, _ = visits.step(prior, after, event.view(e.count, e.seats, 8))
        coverage.append(new.flatten())
        records.append(activity(prior, after, event.view(e.count, e.seats, 8)).flatten(0, 1))
        summary.add_(event*event[:, 1:2])
        if e.dm:
            actor.reset.copy_(event[:, 7] == 0)
            if t+1 < duration*16:
                e.reset_done()
        elif t%64 == 63 and summary[:, 1].all().item():
            break
    data = torch.stack(records).cpu().numpy()
    elapsed = time.monotonic()-start
    stats = contacts(data)
    areas = torch.stack(coverage).cpu().numpy()
    if e.dm:
        stats.update(**spawn_stats(data), **lives(data, areas))
    stats.update(damage=int(data[..., 1].sum()), new_areas=int(areas.sum()),
                 new_areas_per_min=round(60*int(areas.sum())/max(stats['player_seconds'], .01), 2))
    end = summary.cpu().numpy()
    if e.dm and duration < 60:
        end = event.cpu().numpy()
    if not np.isfinite(data).all():
        raise ValueError('bad rollout')
    if not e.dm:
        if not (end[:, 1] == 1).all() or not (np.abs(end[:, 2]) == 1).all():
            raise ValueError('team round failed to resolve')
        team = end[::e.seats]
        stats.update(wins=int((team[:, 2] == 1).sum()), losses=int((team[:, 2] == -1).sum()),
                     side_wins=[int(((team[:, 2] == 1) & (team[:, 5] == s)).sum()) for s in (0, 1)])
    elif duration == 60 and not ((end[:, 1] == 1) & (end[:, 4] == 60*64)).all():
        raise RuntimeError('deathmatch stopped before its time limit')
    stats.update(worlds=e.count, learned_per_world=e.seats, seed=seed, seconds=elapsed,
                 rendered_fps=len(data)*e.n/elapsed)
    extra = {'positions': torch.stack(positions).cpu().numpy()} if trace else {}
    if trace and e.dm:
        extra['last_pose'] = after[..., :5].flatten(0, 1).cpu().numpy()
    if signals:
        extra['signals'] = torch.stack(signals).cpu().numpy()
    if camera:
        extra['camera'] = torch.stack(camera).cpu().numpy()
    if fit_path is not None:
        torch.save(tuple(torch.stack(values).cpu() for values in zip(*features)), fit_path)
    if eliminations:
        extra['eliminations'] = torch.stack(eliminations).cpu().numpy()
    np.savez_compressed(root/f'{tag}.npz', records=data, outcome=end, new_areas=areas, **extra)
    (root/f'{tag}.json').write_text(json.dumps(stats, indent=2, allow_nan=False))
    print(tag, stats)
    return stats


def main(args):
    dest = OUT/'persistent'/args.name
    dest.mkdir(exist_ok=False, parents=True)
    (dest/'run.json').write_text(json.dumps(vars(args), indent=2))
    torch.manual_seed(args.seed)
    net = Network(args.checkpoint)
    bank = load_scenes()
    with Renderer(TEAM_BUILD/'libm6render.so', ASSET, 'de_dust2',
                  args.seats*args.worlds, backend='optix') as r:
        e = TeamWorlds(r, bank, args.worlds, dm=not args.round, seats=args.seats, radius=args.radius,
                       spacing=args.spacing, reaction=args.reaction)
        actor = Actor(net, e.rgb)
        evaluate(e, actor, args.seed, dest, 'evaluation', args.duration)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--seed', type=int, default=631011)
    p.add_argument('--checkpoint', default=INITIAL)
    p.add_argument('--worlds', type=int, default=3)
    p.add_argument('--seats', type=int, default=15)
    p.add_argument('--radius', type=int, default=0)
    p.add_argument('--spacing', type=int, default=0, help='preferred DM opponent spacing, 0 for legacy placement')
    p.add_argument('--reaction', type=int, default=0, help='DM bot delay in ticks, 0 for simulator default')
    p.add_argument('--duration', type=int, default=60, choices=range(1, 61))
    p.add_argument('--round', action='store_true')
    args = p.parse_args()
    if (not args.name.isidentifier() or not 5 <= args.seats <= 15 or args.worlds < 1
            or (args.round and (args.seats != 5 or args.spacing or args.reaction))):
        p.error('supply a unique run identifier and five teammates for standard rounds')
    with torch.cuda.stream(torch.cuda.Stream()):
        main(args)
