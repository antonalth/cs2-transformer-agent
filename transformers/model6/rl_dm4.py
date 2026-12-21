"""Time-boxed synchronous PPO on a single fixed Dust II deathmatch setting."""
import argparse
from dataclasses import asdict
from datetime import timedelta
import json
import os
import time

import numpy as np
import torch
import torch.distributed as dist

from .dm_curriculum import DEFAULT_SEATS, FRAMES, LEVELS
from .rl_dm_report import aggregate
from .rl_encounters import evaluate
from .rl_pilot import ASSET, MODEL, OUT, Renderer
from .rl_suite import digest
from .rl_team import Rollout, save
from .round_env import load_scenes
from .round_policy import DECODER, checkpoint_path
from .team_env import TEAM_BUILD, DM_BUILD, PRIORS, TeamWorlds
from .team_policy import Network, Actor, Replay, Learner
from .team_rewards import prior_tables


WORKERS = 4
SETTINGS = dict(zip(('easy', 'medium', 'normal'), LEVELS, strict=True))
TEST_WORLDS = 3


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--level', choices=SETTINGS, default='medium')
    parser.add_argument('--minutes', type=int, default=120)
    parser.add_argument('--interval', type=int, default=30)
    parser.add_argument('--worlds', type=int, default=3, help='training matches per GPU')
    parser.add_argument('--steps', type=int, default=128)
    parser.add_argument('--lanes', type=int, default=1)
    parser.add_argument('--seed', type=int, default=9451)
    parser.add_argument('--vision-lr', type=float, default=5e-8)
    parser.add_argument('--backbone-lr', type=float, default=5e-7)
    parser.add_argument('--head-lr', type=float, default=1e-5)
    parser.add_argument('--bc', type=float, default=.05)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--benchmark', type=int, default=0, help='run N updates only, without saving')
    args = parser.parse_args(argv)
    if (not args.name.isidentifier() or not 1 <= args.worlds <= 4 or args.benchmark < 0
            or min(args.epochs, args.minutes, args.interval, args.lanes) < 1
            or not 1 <= args.steps <= FRAMES or not 0 <= args.seed < 2**31):
        parser.error('expected a fresh identifier, positive dimensions and one to four worlds per GPU')
    args.arm = 'dm_damage'
    args.dm_seats, args.radius, args.fixed_dm = DEFAULT_SEATS, 0, True
    args.dm_spacing, args.dm_reaction = SETTINGS[args.level]
    return args


def eval_seed(env, rank):
    # 3 worlds per worker, alternating 1 or 2 on each side. Never select by outcome.
    for seed in range(650301+rank*1000, 650401+rank*1000):
        env.start(seed)
        if int(env.extra[::env.seats, 1].sum()) == 1 + rank % 2:
            return seed
    raise RuntimeError('unable to balance validation starts')


@torch.no_grad()
def verify_weights(learner):
    """Compare every parameter to rank 0 after a synchronized update."""
    for module in (learner.model, learner.critic):
        local = torch.nn.utils.parameters_to_vector(module.parameters())
        expected = local.clone()
        dist.broadcast(expected, src=0)
        same = (local == expected).all().int()
        dist.all_reduce(same, op=dist.ReduceOp.MIN)
        if not same.item():
            raise RuntimeError('distributed weights diverged')


def report(dest, tag):
    data, visits, matches = [], [], []
    for rank in range(WORKERS):
        prefix = dest/f'{tag}-r{rank}'
        with np.load(prefix.with_suffix('.npz'), allow_pickle=False) as z:
            trace, areas, end = z['records'], z['new_areas'], z['outcome']
        with np.load(dest/f'baseline-r{rank}.npz', allow_pickle=False) as z:
            np.testing.assert_array_equal(end[:, 5:7], z['outcome'][:, 5:7])
        if (trace.shape != (FRAMES, TEST_WORLDS*DEFAULT_SEATS, 6)
                or not (trace[..., 5] > 0).all() or not (end[:, 4] == 4*FRAMES).all()
                or not (end[:, 1] == 1).all() or areas.shape != trace.shape[:2]):
            raise ValueError('incomplete evaluation')
        data.append(trace)
        visits.append(areas)
        seed = json.loads(prefix.with_suffix('.json').read_text())['seed']
        if seed != json.loads((dest/f'baseline-r{rank}.json').read_text())['seed']:
            raise ValueError('changed evaluation seed')
        for i in range(TEST_WORLDS):
            part = slice(i*DEFAULT_SEATS, (i+1)*DEFAULT_SEATS)
            row = trace[:, part].sum(axis=(0, 1))
            matches.append(dict(seed=seed, world=i, side=int(end[part.start, 5]),
                                damage=int(row[1]), kills=int(row[3]), deaths=int(row[4])))
    if sum(m['side'] for m in matches)*2 != len(matches):
        raise ValueError('unbalanced validation')
    return dict(**aggregate(data, visits), matches=matches)


def validation(dest, tag, test, actor, seed, rank, decisions, update, wall):
    actor.cache[0].zero_()
    actor.cache[1].zero_()
    evaluate(test, actor, seed, dest, f'{tag}-r{rank}')
    dist.barrier()
    if rank == 0:
        result = dict(tag=tag, decisions=decisions, update=update, wall_s=round(wall, 1), **report(dest, tag))
        with (dest/'validation.jsonl').open('a') as log:
            print(json.dumps(result, allow_nan=False), file=log)
        print('validation', {k: result[k] for k in ('tag', 'decisions', 'kills', 'deaths', 'damage_per_min',
                                                   'kills_after_leaving', 'first_contact_s', 'dead_by_1s_pct')})
    dist.barrier()


def summarize(stats, info, args):
    combat = stats['combat']
    if (info['active'] != args.worlds*args.dm_seats*args.steps or stats['spacing'] != args.dm_spacing
            or stats['reaction_ticks'] != args.dm_reaction):
        raise RuntimeError('unexpected rollout size or difficulty')
    counters = dict(active=info['active'], kills=combat['kills'], deaths=combat['deaths'],
                    outgoing=combat['outgoing'], sightings=combat['sightings'], damage=stats['damage'],
                    player_seconds=combat['player_seconds'], new_areas=stats['new_areas'],
                    completed=stats['completed'], reward_sum=stats['reward_sum'])
    avgs = {k: info[k] for k in ('kl', 'kl_start', 'bc_loss', 'value_mse', 'clipped', 'rejected_fraction')}
    values = torch.tensor([*counters.values(), *avgs.values()], device='cuda', dtype=torch.float64)
    dist.all_reduce(values)
    values[len(counters):] /= WORKERS
    row = dict(zip((*counters, *avgs), values.tolist(), strict=True))
    for k in ('active', 'kills', 'deaths', 'sightings', 'outgoing', 'new_areas', 'completed'):
        row[k] = int(row[k])
    return row


def train(args, dest, meta, rank, renderer):
    model = Network(args.checkpoint)
    learner = Learner(model, args, distributed=True)
    verify_weights(learner)
    bank = load_scenes()

    def worlds(count):
        return TeamWorlds(renderer, bank, count, dm=True, seats=args.dm_seats,
                          spacing=args.dm_spacing, reaction=args.dm_reaction)

    local = argparse.Namespace(**vars(args))
    local.seed = meta['seeds'][rank]
    env = worlds(args.worlds)
    rollout = Rollout(env, Actor(model, env.rgb), local, prior_tables(PRIORS, 'cuda'))
    replay = Replay(PRIORS, env, local.seed+11)
    if not args.benchmark:
        test = worlds(TEST_WORLDS)
        actor = Actor(model, test.rgb)
        seed = eval_seed(test, rank)
        validation(dest, 'baseline', test, actor, seed, rank, 0, 0, 0.)
    if rank == 0:
        print('Training', args.level, 'on', env.n*WORKERS, 'player POVs in', args.worlds*WORKERS,
              'worlds,', env.n*WORKERS*args.steps, 'decisions per update.')
    milestones = [*range(args.interval, args.minutes, args.interval), args.minutes]
    start = time.monotonic()
    elapsed, total, update = 0., 0, 0
    with (dest/f'worker-{rank}.jsonl').open('x') as log:
        while True:
            begin = time.monotonic()
            batch, stats = rollout.collect(args.steps)
            info = learner.update(batch, replay.draw(env))
            del batch
            row = summarize(stats, info, args)
            if update == 0:
                verify_weights(learner)
                if not all(g > 0 for g in info['rl_grad']):
                    raise RuntimeError('missing end-to-end gradient')
            torch.cuda.synchronize()
            elapsed += time.monotonic()-begin
            total += row['active']
            update += 1
            wall = time.monotonic()-start
            row.update(decisions=total, update=update, wall_s=round(wall, 2),
                       train_s=round(elapsed, 2), decisions_s=round(total/elapsed, 2))
            print(json.dumps(dict(**stats, **info, update=update, seed=local.seed,
                                  peak_gb=torch.cuda.max_memory_allocated()/1e9), allow_nan=False),
                  file=log, flush=True)
            if rank == 0:
                with (dest/'train.jsonl').open('a') as combined:
                    print(json.dumps(row, allow_nan=False), file=combined)
                if update <= 3 or update % 10 == 0:
                    print('train', row)
            if args.benchmark:
                if update >= args.benchmark:
                    break
                continue
            # Only rank zero reads the control clock. Every rank runs the same collectives.
            due = torch.tensor(int(wall >= 60*milestones[0]), device='cuda')
            dist.broadcast(due, src=0)
            if due.item():
                verify_weights(learner)
                minute = milestones.pop(0)
                if rank == 0:
                    save(dest/f'{total}.pt', learner, meta, total, update)
                    recovery = dict(decisions=total, update=update, actor_optimizer=learner.opt.state_dict(),
                                    critic=learner.critic.state_dict(), critic_optimizer=learner.vopt.state_dict())
                    torch.save(recovery, dest/'optimizer.tmp')
                    (dest/'optimizer.tmp').replace(dest/'optimizer.pt')
                dist.barrier()
                validation(dest, f'minute-{minute}', test, actor, seed, rank, total, update, wall)
                if not milestones:
                    break
    if rank == 0:
        (dest/'finished.json').write_text(json.dumps(dict(**row, total_s=time.monotonic()-start), indent=2))


def main(args):
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', timeout=timedelta(minutes=8), device_id=torch.device('cuda', rank))
    try:
        if dist.get_world_size() != WORKERS or dist.get_rank() != rank:
            raise RuntimeError('requires four local GPUs')
        dest = OUT/'persistent'/args.name
        meta = dict(args={**vars(args), **asdict(DECODER)}, workers=WORKERS,
                    seeds=[args.seed+1009*i for i in range(WORKERS)])
        if rank == 0:
            dest.mkdir(exist_ok=False, parents=True)
            inputs = (MODEL, checkpoint_path(args.checkpoint), PRIORS, OUT/'rounds.npz',
                      DM_BUILD/'libcurriculum.so', TEAM_BUILD/'libm6render.so', TEAM_BUILD/'optix_device.optixir')
            meta['hashes'] = {p.name: digest(p) for p in inputs}
            (dest/'run.json').write_text(json.dumps(meta, indent=2))
            print(meta)
        dist.barrier()
        torch.manual_seed(args.seed)
        capacity = max(TEST_WORLDS, args.worlds)*args.dm_seats
        with torch.cuda.stream(torch.cuda.Stream()), Renderer(
                TEAM_BUILD/'libm6render.so', ASSET, 'de_dust2', capacity, backend='optix') as renderer:
            train(args, dest, meta, rank, renderer)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main(arguments())
