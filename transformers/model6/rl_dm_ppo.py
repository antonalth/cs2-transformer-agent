"""Shared recurrent PPO on complete solo FFA matches, using continuous latent actions."""
import argparse
from datetime import timedelta
import json
import os
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from .decoder import Decoder
from .dm_joint import JointPolicy, RecordedDraw, Trace, demonstration, update_joint, pro_reference
from .dm_steering import Steering, SteeredDecoder
from .dm_temporal import TemporalHead, TemporalDecoder
from .dm_transfer import ScopeHead, Transfer
from .rl_dm_cache import environment, limit
from .rl_dm_routes import load_routes, progress, sequences
from .rl_dm_score import make_actor, ffa_counts
from .rl_encounters import evaluate
from .rl_pilot import ASSET, Renderer, OUT
from .rl_suite import digest
from .round_policy import DECODER, checkpoint_path
from .team_env import TEAM_BUILD, DM_BUILD, PRIORS
from .team_policy import Network, Replay


def rank_change(events, seats, kills):
    """Reward changes in the share of bots beaten, splitting ties equally."""
    t, lane, victim = np.where((events != 0) & (events != 31))
    owner = events[t, lane, victim].astype(int)-1
    count = np.zeros_like(events, dtype=np.int16)
    ok = owner != victim
    np.add.at(count, (t[ok], lane[ok], owner[ok]), 1)
    scores = count.cumsum(0)
    n = len(seats)
    own = scores[:, np.arange(n), seats]
    np.testing.assert_array_equal(own, kills.cumsum(0))
    others = scores[:, np.arange(events.shape[-1]) != seats[:, None]].reshape(len(events), n, -1)
    share = ((own[..., None] > others)+.5*(own[..., None] == others)).mean(-1)
    return np.diff(share, axis=0, prepend=.5), own[-1] > others[-1].max(1)


def rewards(path, support, style_weight=0., habits=(0., 0., 0.), exploration=1., stops=0.):
    with np.load(path) as raw:
        r, pos, cam = raw['records'], raw['positions'], raw['camera']
        events, outcome = raw['eliminations'], raw['outcome']
        if style_weight:
            from .rl_dm_style import style
            human, _ = style(raw)
    board = ffa_counts(events, outcome, r, 1)
    supported, novel = progress(pos, r, support)
    paths = sequences(pos, r, novel)
    _, damage, _, k, death, ticks = np.moveaxis(r, -1, 0)
    rank, first = rank_change(events, outcome[:, 6].astype(int), k)
    # Exclude unexecuted ticks and discontinuities when the camera respawns.
    v = cam.transpose(0, 2, 1, 3).reshape(-1, r.shape[1], 2)
    valid = (np.arange(4)[None, :, None] < ticks[:, None, :]).reshape(-1, r.shape[1])
    live = valid[1:] & valid[:-1]
    live[3::4] &= death[:-1] == 0
    excess = (np.linalg.norm(np.diff(v, axis=0), axis=-1)-6).clip(0, 5)*live
    abrupt = np.vstack([np.zeros_like(k[:1]), excess]).reshape(len(r), 4, -1).sum(1)
    short = k + .003*damage - .38*death - .045*abrupt
    long = rank + .14*k - .05*death + exploration*.028*supported + exploration*.035*paths
    long[-1] += first
    stats = [k.sum(), death.sum(), board['rank_sum'], board['first'], board['top_three'],
             novel.sum(), (paths > 0).sum(), abrupt.sum()]
    if style_weight or any(habits):
        # Credit completed, within-life windows only. No human data or position
        # lookup is used by the actor, either during sampling or at inference.
        bonus = style_weight*human if style_weight else np.zeros_like(short)
        if any(habits):
            from .rl_dm_habits import rewards as habit_rewards
            with np.load(path) as raw:
                human_terms = habit_rewards(raw, novel, stops)
            bonus += human_terms @ np.asarray(habits, dtype='f')
        short = short+bonus
        stats.extend((bonus.sum(), np.abs(bonus).sum()))
    return np.stack((short, long), -1).astype('f'), death, stats


def gae(reward, death, values):
    """Short credit stops at death. Match credit crosses lives but never episodes."""
    discounts = np.empty_like(reward)
    discounts[..., 0] = .993*(1-death)
    discounts[..., 1] = .999
    discounts[-1] = 0.
    next_v = np.roll(values, -1, axis=0)
    adv = reward + discounts*next_v - values
    discounts *= np.array([.958, .998], np.float32)
    for t in range(len(adv)-2, -1, -1):
        adv[t] += discounts[t]*adv[t+1]
    return adv


def likelihood_ratio(mean, old, sample, noise=1.):
    # The simulator consumes a bounded transformation of the latent action.
    # Variance stays fixed within an update. Downstream decoder probabilities cancel.
    return ((sample-old).square()-(sample-mean).square()).sum(-1)*(.5/noise**2)


def normalize(adv, renew):
    kept = adv[renew]
    stats = torch.stack([kept.sum(0), kept.square().sum(0), kept.new_full((2,), len(kept))])
    dist.all_reduce(stats)
    mean, second = stats[:2]/stats[2]
    return ((adv-mean)/(second-mean.square()).clamp_min(1e-5).sqrt()).clamp(-6, 6)


def update(args, net, opt, rollout, reward, death, step):
    h, x, old, value, sample, renew = rollout
    advantage = torch.from_numpy(gae(reward, death, value.cpu().numpy())).to(value.device)
    target = advantage+value
    scaled = normalize(advantage, renew)
    score = (scaled[..., 0]+args.long_weight*scaled[..., 1])/(1+args.long_weight**2)**.5
    with torch.no_grad():
        replay, v, _ = net.module(h, x)
        error = torch.maximum((replay-old).abs().max(), (v-value).abs().max())
        dist.all_reduce(error, op=dist.ReduceOp.MAX)
        if not error.item() < .003:
            raise RuntimeError(f'online and replay policies diverged: {error.item()}')
    net.train()
    metrics = []
    order = torch.Generator(device=h.device).manual_seed(1341+step*71+dist.get_rank())
    for epoch in range(args.epochs):
        shuffle = torch.randperm(args.worlds, generator=order, device=h.device)
        for ids in shuffle.split(args.batch):
            mean, pred, _ = net(h[:, ids], x[:, ids])
            mask = renew[:, ids]
            logratio = likelihood_ratio(mean, old[:, ids], sample[:, ids], args.noise)
            ratio = logratio.clamp(-10, 10).exp()
            a = score[:, ids]
            surrogate = torch.minimum(ratio*a, ratio.clamp(.8, 1.2)*a)
            kl = (.5/args.noise**2)*(mean-old[:, ids]).square().sum(-1)
            anchor = .5*mean.square().sum(-1)
            policy = ((-surrogate+args.anchor*anchor)*mask).sum()/mask.sum()
            critic = torch.nn.functional.smooth_l1_loss(pred, target[:, ids])
            loss = policy+.3*critic
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), .8, error_if_nonfinite=True)
            opt.step()
            metrics.append(torch.stack([((v.detach()*mask).sum()/mask.sum()) for v in
                                        (kl, anchor, (ratio-1).abs()>.2)]))
        recent = metrics[-(args.worlds//args.batch):]
        divergence = torch.stack(recent).mean(0)[0].clone()
        dist.all_reduce(divergence, op=dist.ReduceOp.AVG)
        if divergence.item() > .045:
            break
    stats = torch.stack(metrics).mean(0)
    dist.all_reduce(stats, op=dist.ReduceOp.AVG)
    return dict(kl=float(stats[0]), anchor=float(stats[1]), clipped=float(stats[2]),
                replay_error=float(error), updates=len(metrics), renew=float(renew.float().mean()))


def restore_optimizer(opt, path):
    """A run's rolling AdamW state belongs only to its latest completed checkpoint."""
    meta = torch.load(path, weights_only=True, map_location='cpu', mmap=True)['joint_ppo']
    if path.stem != str(meta['step']) or path.parent.name != meta['args']['name']:
        raise ValueError('incompatible optimizer checkpoint')
    expected = meta.get('optimizer_steps')
    if expected is None:
        # Older joint bundles record updates only in the training log.
        rows = [json.loads(line) for line in (path.parent/'train.jsonl').read_text().splitlines()]
        if [row['step'] for row in rows] != list(range(1, meta['step']+1)):
            raise ValueError('expected latest checkpoint for rolling optimizer')
        expected = sum(row['updates'] for row in rows)
    state = torch.load(path.parent/'optimizer.pt', weights_only=True, map_location='cpu', mmap=True)
    old, new = state['param_groups'], opt.param_groups
    sizes = lambda groups: [(g['name'], len(g['params'])) for g in groups]
    if sizes(old) != sizes(new) or len(state['state']) != sum(len(g['params']) for g in new):
        raise ValueError('optimizer parameter groups changed')
    for group in old:
        count = meta.get('scope_steps') if group['name'] == 'scope' else expected
        if {int(state['state'][key]['step']) for key in group['params']} != {count}:
            raise ValueError('optimizer and policy are at different steps')
    for saved, current in zip(old, new):
        saved['lr'] = current['lr']
    opt.load_state_dict(state)
    return expected, meta.get('total_rollouts', meta['step'])


def train(args, renderer, root, rank, parent):
    cfg = argparse.Namespace(**parent)
    net = Network(args.checkpoint).requires_grad_(False)
    if args.joint and not (cfg.sample and cfg.local and cfg.local['args'].get('pixels')
                           and parent.get('adapt') is not None and args.duration*16 <= net.net.c.context):
        raise ValueError('joint PPO requires a calibrated, sampled RGB policy and a match within its context')
    env = environment(renderer, args.worlds, True, args.players//2, True, 'normal')
    actor = make_actor(net, env.rgb, cfg.local, cfg, record=args.joint)
    draw = Decoder(args.action_noise if args.joint else cfg.sigma, cfg.temp, DECODER.hold)
    decoder = SteeredDecoder(Steering(**cfg.steering), RecordedDraw(draw) if args.joint else draw,
                             env.rgb, cfg.threshold)
    torch.manual_seed(args.seed)
    starting = parent.get('temporal_head')
    head = (TemporalHead.load(starting) if starting else TemporalHead(net.net.c.width)).cuda()
    add_scope = args.transfer and head.scope is None
    if add_scope:
        head.scope = ScopeHead(cfg.temp).cuda()
    if head.scope is not None and not args.transfer:
        raise ValueError('continue a scope checkpoint with --transfer')
    learner = JointPolicy(actor, head) if args.joint else head
    shared = DDP(learner, device_ids=[rank], broadcast_buffers=False)
    groups = learner.groups(args) if args.joint else shared.parameters()
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=.01, fused=True)
    if head.scope is not None and not add_scope:
        opt.add_param_group(dict(name='scope', lr=.0006, params=list(head.scope.parameters())))
    optimizer_steps, prior_rollouts = 0, 0
    if args.resume_optimizer:
        optimizer_steps, prior_rollouts = restore_optimizer(opt, checkpoint_path(args.checkpoint))
        if rank == 0:
            print('Restored AdamW at update', optimizer_steps, flush=True)
    if add_scope:
        opt.add_param_group(dict(name='scope', lr=.0006, params=list(head.scope.parameters())))
    steer = TemporalDecoder(actor, decoder, head, gain=parent.get('gain', 1.),
                            travel_camera=parent.get('travel_camera', 1.))
    routes = load_routes()
    src = digest(checkpoint_path(args.checkpoint))
    if args.joint:
        steer = Trace(steer, args.duration*16)
        replay = Replay(PRIORS, env, args.seed+11+rank) if args.bc else None
        sizes = {g['name']:sum(p.numel() for p in g['params']) for g in opt.param_groups}
        if any(p.requires_grad for p in net.encoder.parameters()):
            raise RuntimeError('DINO must stay frozen')
        if rank == 0:
            print('Trainable parameters', sizes, 'total', sum(sizes.values()), flush=True)
            (root/'trainable.json').write_text(json.dumps(sizes, indent=2))
    decisions = 0
    offset = 0
    if args.pro_kl:
        from .rl_pilot import load, MODEL
        teacher = load(MODEL).requires_grad_(False)
        for block in teacher.blocks:
            block.packed_decode = True
        (root/'reference.sha256').write_text(digest(MODEL))
    if args.discriminator:
        from .rl_dm_human import MotionPrior, BANK
        prior = MotionPrior(args.seed+31)
        (root/'bank.sha256').write_text(digest(BANK))
        if not args.resume_client:
            # Warm-start both arms on the same negative examples, drawn
            # exclusively from the parent policy's training trajectories.
            base = checkpoint_path(args.checkpoint)
            for idx in range(max(1, int(base.stem)-2), int(base.stem)+1):
                with np.load(base.parent/f'train{idx:03d}_r0.npz') as raw:
                    prior.step(raw)
    if args.resume_client:
        path = checkpoint_path(args.checkpoint)
        prev = torch.load(path, map_location='cpu', mmap=True, weights_only=True)['joint_ppo']
        offset, decisions = prev['step'], prev['decisions']
        if args.discriminator:
            prior.restore(torch.load(path.with_suffix('.disc.pt'), map_location='cpu', weights_only=True))
        ignore = {'name','checkpoint','resume_client'}
        for key,value in vars(args).items():
            if key not in ignore and prev['args'].get(key)!=value:
                raise ValueError(f'client resumption changed {key}')
        if offset>=args.steps:
            raise ValueError('client trial already complete')
        if replay:
            if 'bc_state' in prev:
                replay.rng.bit_generator.state=prev['bc_state']
            else:
                # Older runs drew one BC batch per optimizer attempt, including early stops.
                for line in (path.parent/'train.jsonl').read_text().splitlines():
                    row=json.loads(line)
                    for _ in range(row['updates']+int(row['stopped'])+row.get('rejected',0)):
                        replay.rng.integers(len(replay.scene), size=replay.size)
    for step in range(offset+1, args.steps+1):
        start = time.monotonic()
        duration = args.duration
        if step == args.steps and args.last_duration is not None:
            duration = args.last_duration
            steer = Trace(steer.steer, duration*16)
        workers = dist.get_world_size()
        decisions += args.worlds*workers*duration*16
        seed = args.seed+workers*(step-1)+rank
        head.eval()
        steer.reset_match(torch.Generator(device='cuda').manual_seed(seed+500000), args.noise)
        for cache in actor.cache:
            cache.zero_()
        tag = f'train{step:03d}_r{rank}'
        transfer = Transfer(env, step, args.steps, seed, args.client_profile) if args.transfer else None
        evaluate(env, actor, seed, root, tag, duration=duration, trace=True,
                 steering=steer, camera_trace=True, transfer=transfer)
        reward, death, stats = rewards(root/f'{tag}.npz', routes, args.style_weight, args.habits,
                                       args.exploration, args.stops)
        aggregate = torch.tensor(stats, dtype=torch.float64, device='cuda')
        dist.all_reduce(aggregate)
        if args.joint:
            with np.load(root/f'{tag}.npz') as raw:
                if args.discriminator:
                    bonus, disc_stats = prior.step(raw)
                    reward[...,0] += args.discriminator*bonus
                    disc_stats['abs_per_world'] = float(args.discriminator*np.abs(bonus).sum()/args.worlds)
                ticks = torch.from_numpy(raw['records'][..., 5]).cuda()
                if transfer:
                    ticks, scope_target, counts = transfer.finish(ticks)
                    dist.all_reduce(counts)
                data = steer.finish(ticks)
                if transfer:
                    data['scope_target'] = scope_target
            if args.pro_kl:
                data['pro'] = pro_reference(teacher, data)
            value = data['value']
            advantage = torch.from_numpy(gae(reward, death, value.cpu().numpy())).cuda()
            scaled = normalize(advantage, data['valid'][..., 0])
            score = (scaled[..., 0]+args.long_weight*scaled[..., 1])/(1+args.long_weight**2)**.5
            metrics = update_joint(args, shared, opt, data, score, advantage+value, prior_rollouts+step-offset, draw,
                                   lambda: demonstration(replay, env, net))
            del data
        else:
            metrics = update(args, shared, opt, steer.trajectory(), reward, death, step)
        optimizer_steps += metrics['updates']
        with torch.no_grad():
            weights = torch.nn.utils.parameters_to_vector(learner.parameters())
            ref = weights.clone()
            dist.broadcast(ref, 0)
            mismatch = (weights-ref).abs().max()
            dist.all_reduce(mismatch, op=dist.ReduceOp.MAX)
            if mismatch.item() != 0:
                raise RuntimeError('unsynchronized policy')
        if rank == 0:
            flat = aggregate.tolist()
            n = args.worlds*workers
            row = dict(step=step, matches=n, duration=duration, decisions=decisions, optimizer_steps=optimizer_steps,
                       kills=int(flat[0]), deaths=int(flat[1]),
                       rank=flat[2]/n, first=int(flat[3]), top3=int(flat[4]), cells=flat[5]/n,
                       routes=flat[6]/n, abrupt=flat[7]/n, elapsed=time.monotonic()-start, **metrics)
            if args.style_weight or any(args.habits):
                row.update(style_return=flat[8]/n, style_abs=flat[9]/n)
            if args.discriminator:
                row['discriminator'] = disc_stats
            if transfer:
                delay, capable, scoped, requests, correct, starts, lives = counts.tolist()
                row.update(delay_ticks=delay/(n*duration*16), capable=capable, scoped=scoped,
                           secondary=requests, on_scopable=correct, scoped_starts=starts, lives=lives)
            with (root/'train.jsonl').open('a') as log:
                print(json.dumps(row, allow_nan=False), file=log)
            print(row)
            if args.joint:
                # Save a standalone evaluation bundle. Keep the parent decoder
                # noise for evaluation, excluding exploration noise used by PPO.
                output = torch.load(checkpoint_path(args.checkpoint), map_location='cpu',
                                    weights_only=True, mmap=True)
                output['policy'] = net.net.state_dict()
                output['dm']['local']['head'] = actor.head.state_dict()
                output['dm'].update(temporal_head=head.export(), base=args.checkpoint, steering=cfg.steering,
                                    threshold=cfg.threshold, local_temp=cfg.local_temp,
                                    travel_camera=parent.get('travel_camera', 1.), focus=parent.get('focus', 0.))
                output['joint_ppo'] = dict(step=step, checkpoint_hash=src, args=vars(args),
                                           decisions=decisions, optimizer_steps=optimizer_steps,
                                           total_rollouts=prior_rollouts+step-offset)
                if args.client_profile and args.single_gpu and replay:
                    output['joint_ppo']['bc_state'] = replay.rng.bit_generator.state
                if head.scope is not None:
                    output['joint_ppo']['scope_steps'] = int(opt.state[next(head.scope.parameters())]['step'])
                torch.save(opt.state_dict(), root/'optimizer.pending')
                (root/'optimizer.pending').replace(root/'optimizer.pt')
                if args.discriminator:
                    torch.save(prior.state(), root/f'{step}.disc.pt')
            else:
                output = dict(temporal_head=head.export(), checkpoint_hash=src, step=step,
                              optimizer=opt.state_dict(), args=vars(args))
            torch.save(output, root/'pending.pt')
            (root/'pending.pt').replace(root/f'{step}.pt')
        dist.barrier()


def main(args):
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', timeout=timedelta(minutes=4), device_id=torch.device('cuda', rank))
    try:
        if dist.get_world_size() != (1 if args.single_gpu else 4) or dist.get_rank() != rank:
            raise ValueError('unexpected local GPU group')
        limit(26500 if args.joint else 7200)
        root = OUT/'persistent'/args.name
        path = checkpoint_path(args.checkpoint)
        parent = torch.load(path, map_location='cpu', weights_only=True, mmap=True)['dm']
        overrides = {k: getattr(args, k) for k in vars(Steering()) if getattr(args, k) is not None}
        if overrides:
            parent['steering'] = vars(Steering(**{**parent['steering'], **overrides}))
        for key in ('travel_camera', 'focus', 'threshold', 'local_temp'):
            if getattr(args, key) is not None:
                parent[key] = getattr(args, key)
        if rank == 0:
            root.mkdir(exist_ok=False)
            meta = dict(**vars(args), checkpoint_hash=digest(path),
                        simulator_hash=digest(DM_BUILD/'libffa.so'), workers=dist.get_world_size(), level='normal')
            if args.transfer:
                meta['transfer_hash'] = digest(DM_BUILD/'libtransfer.so')
            (root/'run.json').write_text(json.dumps(meta, indent=2))
        dist.barrier()
        with torch.cuda.stream(torch.cuda.Stream()), Renderer(
                TEAM_BUILD/'libeval.so', ASSET, 'de_dust2', args.worlds, backend='optix') as renderer:
            train(args, renderer, root, rank, parent)
    finally:
        dist.destroy_process_group()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--checkpoint')
    p.add_argument('--seed', type=int, default=910013)
    p.add_argument('--worlds', type=int)
    p.add_argument('--batch', type=int)
    p.add_argument('--duration', type=int, default=60)
    p.add_argument('--steps', type=int, default=10)
    p.add_argument('--epochs', type=int)
    p.add_argument('--lr', type=float, help='learning rate of the recurrent head')
    p.add_argument('--noise', type=float, help='standard deviation of the latent policy before gain')
    p.add_argument('--anchor', type=float, default=.006)
    p.add_argument('--long-weight', type=float, default=.55)
    p.add_argument('--joint', action='store_true', help='update every neural module except DINO')
    p.add_argument('--transfer', action='store_true', help='per-life lag, RGB augmentation and scope curriculum')
    p.add_argument('--client-profile', choices=['matched','latency','visual','both'],
                   help='24-player client controls and gear, with optional latency and 640x480 visual variation')
    p.add_argument('--single-gpu', action='store_true', help='one independent experiment on one GPU')
    p.add_argument('--resume-client', action='store_true', help='continue the same client trial in a new directory')
    p.add_argument('--players', type=int, default=24, choices=range(10,31,2))
    p.add_argument('--resume-optimizer', action='store_true', help='continue AdamW from the latest joint bundle')
    p.add_argument('--last-duration', type=int, help='shorter final rollout in seconds for an exact decision budget')
    p.add_argument('--backbone-lr', type=float, default=5e-6)
    p.add_argument('--action-lr', type=float, default=3e-5)
    p.add_argument('--local-lr', type=float, default=3e-6)
    p.add_argument('--action-noise', type=float, default=.35)
    p.add_argument('--bc', type=float, default=.015)
    p.add_argument('--pro-kl', type=float, default=0., help='frozen BC conditional action KL weight')
    p.add_argument('--discriminator', type=float, default=0., help='context-matched trajectory reward weight')
    p.add_argument('--style-weight', type=float, default=0.,
                   help='weight of the optional half-second human motion reward')
    p.add_argument('--habits', nargs=3, type=float, default=(0., 0., 0.), metavar=('CAMERA', 'PLACE', 'BUTTON'))
    p.add_argument('--exploration', type=float, default=1., help='multiplier of the route reward')
    p.add_argument('--stops', type=float, default=0., help='extra first-pause credit within the place reward')
    p.add_argument('--camera-prior', type=float, default=0.,
                   help='direct penalty on excess path in 250 ms of mean controls for joint PPO')
    p.add_argument('--travel-camera', type=float)
    p.add_argument('--focus', type=float)
    p.add_argument('--threshold', type=float)
    p.add_argument('--local-temp', type=float)
    for key in vars(Steering()):
        p.add_argument('--'+key, type=float)
    args = p.parse_args(argv)
    if not (0 <= args.pro_kl <= 1 and 0 <= args.discriminator <= 1):
        p.error('human prior weights must be in [0,1]')
    if (args.pro_kl or args.discriminator) and not (args.single_gpu and args.joint and args.client_profile):
        p.error('human priors use independent single-GPU joint client runs')
    if args.resume_client and not (args.single_gpu and args.resume_optimizer and args.client_profile):
        p.error('resumption requires a single-GPU client profile and optimizer')
    if args.client_profile:
        if args.players!=24 or args.transfer:
            p.error('client profiles use 24 players and replace --transfer')
        args.transfer = True
    if args.transfer and not args.joint:
        p.error('--transfer requires joint PPO')
    if not 0 <= args.stops <= 20 or (args.stops and not args.habits[1]):
        p.error('stops requires a positive place weight and a multiplier in [0,20]')
    if (not all(0 <= v <= 1 for v in args.habits) or not 0 <= args.exploration <= 5
            or args.travel_camera is not None and not 0 <= args.travel_camera <= 1
            or args.focus is not None and not 0 <= args.focus <= 10):
        p.error('invalid human motion reward or decoder settings')
    if not 0 <= args.camera_prior <= 2 or (args.camera_prior and not args.joint):
        p.error('camera prior requires a joint policy and weight in [0,2]')
    if (args.local_temp is not None and not 0 < args.local_temp <= 10
            or args.threshold is not None and not np.isfinite(args.threshold)):
        p.error('invalid visual decoder settings')
    if not args.joint and (args.travel_camera is not None or args.focus is not None
                           or args.threshold is not None or args.local_temp is not None
                           or any(getattr(args, k) is not None for k in vars(Steering()))):
        p.error('saved decoder overrides require a joint policy')
    if not args.joint and (args.resume_optimizer or args.last_duration is not None):
        p.error('optimizer continuation and a shorter final rollout require --joint')
    if args.last_duration is not None and not 2 <= args.last_duration <= args.duration:
        p.error('invalid final duration')
    # Joint rollouts store both RGB and patches. Bound the default working set
    # on a 32 GiB GPU and preserve the original temporal-only defaults.
    if args.joint:
        defaults = dict(worlds=24, batch=4, epochs=2, lr=.0001, noise=.35, checkpoint='dm98_second/153600')
    else:
        defaults = dict(worlds=48, batch=8, epochs=4, lr=.0015, noise=1., checkpoint='dm88_fresh/153600')
    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.joint and not (8 <= args.worlds and 0 <= args.bc <= 1 and .05 <= args.action_noise <= 2
                           and all(0 < lr <= .01 for lr in (args.backbone_lr, args.action_lr, args.local_lr))):
        p.error('invalid joint training settings')
    if not (args.name.isidentifier() and 1 <= args.batch <= args.worlds <= 60 and args.worlds%args.batch == 0
            and 2 <= args.duration <= 60 and 1 <= args.steps <= 64 and 1 <= args.epochs <= 10
            and 0 < args.lr <= .03 and .05 <= args.noise <= 3
            and 0 <= args.anchor <= 1 and 0 <= args.long_weight <= 10 and 0 <= args.style_weight <= 1):
        p.error('invalid run or hyperparameters')
    return args


if __name__ == '__main__':
    main(parse_args())
