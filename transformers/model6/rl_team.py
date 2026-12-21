"""Model 6.3. All seats learned, recurrent PPO from pixels, optional DM warmup."""
import argparse
from dataclasses import asdict
import json
import time

import torch

from .decoder import execute
from .dm_curriculum import EpisodeStats, Schedule, LEVELS, FRAMES, DEFAULT_SEATS
from .rl_encounters import evaluate, INITIAL
from .rl_pilot import ASSET, Renderer, OUT, MODEL
from .rl_rounds import MILESTONES
from .rl_suite import digest
from .round_env import load_scenes
from .round_policy import DECODER, checkpoint_path
from .team_env import TEAM_BUILD, DM_BUILD, PRIORS, TeamWorlds, activity, contacts
from .team_policy import Network, Actor, Replay, Learner
from .team_rewards import ARMS, TERMS, Rewards, Visits, prior_tables, deathmatch_reward

DM_ARMS = ('dm', 'dm_damage')


class Rollout:
    def __init__(self, env, actor, args, tables, schedule=None):
        self.e, self.actor = env, actor
        self.schedule = schedule
        self.frames = 0
        self.episode = EpisodeStats(env.n) if env.dm else None
        self.rng = torch.Generator(device='cuda').manual_seed(args.seed)
        self.rewards = Rewards(tables, env.count, 'human' if args.arm in DM_ARMS else args.arm)
        self.credit_damage = args.arm == 'dm_damage'
        self.visits = Visits(env.count, env.seats, env.rgb.device)
        self.scale = env.extra.new_tensor([2000, 2000, 300, 180, 90, 1, 3, 100, 1])
        self.tick = torch.arange(4, device='cuda')
        env.start(880301 + args.seed)
        actor.reset.fill_(True)

    def state(self, rows):
        extra = self.e.extra[::self.e.seats]
        return torch.cat(((rows[..., :9]/self.scale).flatten(1), extra[:, [1, 3, 4, 5, 6]]), -1)

    @torch.no_grad()
    def collect(self, steps, *, capture=None):
        e, actor = self.e, self.actor
        initial_spacing, initial_reaction = e.spacing, e.reaction or 12
        w, k, n = e.count, e.seats, e.n
        prefix = tuple(v.clone() for v in actor.cache)
        rgb = e.rgb.new_empty(n, steps, 240, 320, 3)
        flow = e.extra.new_empty(n, steps, actor.model.net.c.motion_dim)
        reset = actor.reset.new_empty(n, steps)
        raw = e.extra.new_empty(n, steps, 4, 11)
        params = e.extra.new_empty(n, steps, 4, 15)
        ticks = reset.new_empty(n, steps, 4)
        reward = e.extra.new_empty(steps, w, k)
        done = reset.new_empty(steps, w)
        state = e.extra.new_empty(steps+1, w, 275)
        components = e.extra.new_zeros(steps, w, len(TERMS))
        events = e.extra.new_empty(steps, w, k, 8)
        records = e.extra.new_empty(steps, n, 6)
        areas = e.extra.new_zeros(())
        for t in range(steps):
            e.project()
            rows = e.scan(contact=True)
            prior = e.select(rows)
            x = e.extra[::k].clone()
            state[t].copy_(self.state(rows))
            rgb[:, t].copy_(e.view())
            reset[:, t].copy_(actor.reset)
            h, motion = actor.decide()
            flow[:, t].copy_(motion)
            dist = actor.model.net.chunk(h)
            params[:, t].copy_(torch.cat(dist, -1))
            u = DECODER.draw(dist, self.rng)
            raw[:, t].copy_(u)
            action = execute(u)
            events[t].copy_(e.play(action).view(w, k, 8))
            event = events[t]
            ticks[:, t].copy_(self.tick < event[..., 0].reshape(n, 1))
            done[t].copy_(event[:, 0, 1])
            after = e.select(e.scan())
            record = activity(prior, after, event)
            new, bonus = self.visits.step(prior, after, event)
            areas.add_(new.sum())
            records[t].copy_(record.flatten(0, 1))
            if e.dm:
                r, movement = deathmatch_reward(record, prior, after, credit_damage=self.credit_damage)
                reward[t].copy_(r + bonus)
                components[t, :, 2] = (movement*(.05/160) + bonus).mean(1)
                actor.reset.copy_((event[..., 7]==0).flatten() | event[..., 1].bool().flatten())
                # All DM worlds start together and run exactly 960 decisions.
                # Every seat is active at the beginning of each decision.
                self.frames += 1
                if self.schedule and self.frames % FRAMES == 0:
                    e.spacing, e.reaction = self.schedule.settings(self.frames*n)
            else:
                e.project()
                post = e.extra[::k, 4].bool()
                frame = (x[:, 6]*(155*16)).round().long()
                r, parts = self.rewards.step(prior, x[:, 1], frame, x[:, 4].bool(), post,
                                             action.view(w, k, 4, 11), event)
                components[t].copy_(parts)
                reward[t].copy_(r[:, None])
                actor.reset.copy_(event[..., 1].flatten())
            e.reset_done()
        # Bootstrap from the critic only. No observation is consumed twice.
        e.project()
        state[-1].copy_(self.state(e.scan()))
        if not e.dm and (done & ((events[:, :, 0, 2] == 0) | (events[:, :, 0, 3] == 6))).any():
            raise RuntimeError('invalid round result')
        data = records.cpu().numpy()
        if capture is not None:
            capture(rgb, raw, data, events)
        stats = dict(phase='dm' if e.dm else 'round', completed=int(done.sum()),
                     wins=int((events[:, :, 0, 2]>0).sum()), max_s=float(events[..., 4].max())/64.,
                     cache_frames=int(actor.cache[1].max()),
                     reward_sum=float(reward.sum()), new_areas=int(areas),
                     components=dict(zip(TERMS, components.sum((0, 1)).tolist())),
                     combat=contacts(data))
        if e.dm:
            stats.update(seats=k, spacing=initial_spacing, reaction_ticks=initial_reaction,
                         damage=float(data[..., 1].sum()))
            episode = self.episode.append(data, initial_reaction, initial_spacing)
            if stats['completed'] != (w if episode else 0):
                raise RuntimeError('deathmatch clocks diverged')
            if episode:
                stats['episode'] = episode
        return (prefix, rgb, flow, reset, raw, params, ticks, state, reward, done), stats


def save(path, learner, meta, decisions, update):
    snapshot = dict(policy=learner.model.net.state_dict(), vision=learner.model.encoder.state_dict(),
                    args=meta['args'], provenance=meta['hashes'], decisions=decisions, update=update)
    temp = path.with_suffix('.tmp')
    torch.save(snapshot, temp)
    temp.replace(path)


def train(args, renderer, bank, model, dest, meta):
    tables = prior_tables(PRIORS, 'cuda')
    learner = Learner(model, args)
    total = update = 0
    elapsed = 0.
    targets = [m for m in MILESTONES if m < args.decisions] + [args.decisions]
    evaluations = []
    if not args.benchmark:
        test = TeamWorlds(renderer, bank, args.eval_worlds)
        dm_test = TeamWorlds(renderer, bank, 3, dm=True, seats=15)
        for scenario, suffix in ((dm_test, '-dm'), (test, '')):
            evaluations.append((scenario, Actor(model, scenario.rgb), suffix))

    def phase(dm):
        schedule = Schedule(args.dm_seats, args.dm_until, args.dm_spacing) if dm and args.dm_curriculum else None
        seats = args.dm_seats if dm else 5
        worlds = args.worlds*5//seats
        spacing, reaction = schedule.settings(0) if schedule else (args.dm_spacing if dm else 0, 0)
        env = TeamWorlds(renderer, bank, worlds, dm=dm, seats=seats, radius=args.radius,
                         spacing=spacing, reaction=reaction)
        return Rollout(env, Actor(model, env.rgb), args, tables, schedule)

    stream = phase(args.arm in DM_ARMS)
    replay = Replay(PRIORS, stream.e, args.seed + 11)
    print('parameters', sum(p.numel() for p in model.parameters()), 'learners', stream.e.n)
    with (dest/'train.jsonl').open('x') as log:
        while targets:
            if stream.e.dm and total >= args.dm_until:
                # The curriculum transition is an explicit scenario boundary.
                stream = phase(False)
                print('starting full team rounds at', total)
            steps = args.steps
            if not args.benchmark:
                steps = min(steps, max(32, (targets[0]-total+stream.e.n-1)//stream.e.n))
            torch.cuda.synchronize()
            start = time.monotonic()
            batch, row = stream.collect(steps)
            info = learner.update(batch, replay.draw(stream.e))
            del batch
            torch.cuda.synchronize()
            elapsed += time.monotonic() - start
            total += info['active']
            update += 1
            row.update(**info, decisions=total, update=update, seconds=elapsed,
                       decisions_s=total/elapsed, peak_gb=torch.cuda.max_memory_allocated()/1e9)
            if update == 1 and not all(v > 0 for v in row['rl_grad']):
                raise RuntimeError('missing end-to-end policy gradient')
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            if update <= 3 or update % 10 == 0 or args.benchmark:
                print(row)
            if args.benchmark:
                if update == args.benchmark:
                    break
            else:
                while targets and total >= targets[0]:
                    tag = str(targets.pop(0))
                    save(dest/f'{tag}.pt', learner, meta, total, update)
                    print('saved', tag, 'at', total)
                    for scenario, actor, suffix in evaluations:
                        evaluate(scenario, actor, 631011, dest, tag + suffix)


def main(args):
    torch.manual_seed(args.seed)
    dest = OUT/'persistent'/args.name
    dest.mkdir(exist_ok=False, parents=True)
    inputs = (MODEL, checkpoint_path(args.checkpoint), PRIORS, OUT/'rounds.npz',
              TEAM_BUILD/'libteam.so', TEAM_BUILD/'libm6render.so', TEAM_BUILD/'optix_device.optixir')
    if args.dm_spacing or args.dm_curriculum:
        inputs += (DM_BUILD/'libcurriculum.so',)
    meta = dict(args={**vars(args), **asdict(DECODER)}, hashes={f.name: digest(f) for f in inputs})
    if args.dm_curriculum:
        meta['args']['dm_schedule'] = [
            dict(spacing=s if args.dm_spacing is None else args.dm_spacing, reaction_ticks=t)
            for s, t in LEVELS]
    (dest/'run.json').write_text(json.dumps(meta, indent=2))
    print(meta)
    model = Network(args.checkpoint)
    bank = load_scenes()
    with Renderer(TEAM_BUILD/'libm6render.so', ASSET, 'de_dust2',
                  max(args.worlds, args.eval_worlds, 9)*5, backend='optix') as r:
        train(args, r, bank, model, dest, meta)


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--arm', choices=(*ARMS, *DM_ARMS), default='human')
    p.add_argument('--checkpoint', default=INITIAL)
    p.add_argument('--worlds', type=int, default=9)
    p.add_argument('--eval-worlds', type=int, default=24)
    p.add_argument('--steps', type=int, default=128)
    p.add_argument('--lanes', type=int, default=1)
    p.add_argument('--seed', type=int, default=7611)
    p.add_argument('--vision-lr', type=float, default=5e-8)
    p.add_argument('--backbone-lr', type=float, default=5e-7)
    p.add_argument('--head-lr', type=float, default=1e-5)
    p.add_argument('--bc', type=float, default=.05)
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--decisions', type=int, default=10_000_000)
    p.add_argument('--benchmark', type=int, default=0)
    p.add_argument('--dm-until', type=int, default=2_000_000)
    p.add_argument('--dm-seats', type=int, help='players per side during DM practice')
    p.add_argument('--dm-spacing', type=int, help='preferred initial opponent distance, 0 for original spawns')
    p.add_argument('--dm-curriculum', action='store_true', help='progress through three bot difficulties')
    p.add_argument('--radius', type=int, default=0)
    args = p.parse_args(argv)
    if args.arm not in DM_ARMS and (args.dm_curriculum or args.dm_seats is not None or args.dm_spacing is not None):
        p.error('deathmatch options require --arm dm or dm_damage')
    if args.dm_seats is None:
        args.dm_seats = DEFAULT_SEATS if args.dm_curriculum else 15
    if args.dm_spacing is None and not args.dm_curriculum:
        args.dm_spacing = 0
    if not 5 <= args.dm_seats <= 15 or not 0 <= (args.dm_spacing or 0) <= 4096:
        p.error('expected 5 to 15 seats and 0 to 4096 spacing')
    if (not args.name.isidentifier() or args.worlds < 3 or args.steps > FRAMES
        or min(args.steps, args.lanes, args.epochs, args.decisions, args.eval_worlds, args.dm_until) <= 0):
        p.error('supply a unique run identifier, positive dimensions, and at least three worlds')
    return args


if __name__ == '__main__':
    args = arguments()
    with torch.cuda.stream(torch.cuda.Stream()):
        main(args)
