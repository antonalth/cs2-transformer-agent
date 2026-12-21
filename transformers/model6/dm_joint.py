"""Recurrent PPO replay with frozen DINO patches and trainable RGB and temporal branches."""
from contextlib import nullcontext

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from .decoder import execute, kl, logp
from .dm_temporal import inputs


class RecordedDraw:
    """Keep the original samples before camera smoothing, clipping and simulator ticks."""
    def __init__(self, decoder):
        self.decoder = decoder

    def __call__(self, params, generator):
        self.params = torch.cat(params, -1)
        self.sample = self.decoder.draw(params, generator)
        return execute(self.sample)


class Trace:
    def __init__(self, steer, steps):
        self.steer = steer
        self.steps = steps
        self.data = {}

    def reset_match(self, sampler, noise):
        self.steer.reset_match(sampler, noise)
        self.t = 0

    def __call__(self, controls, generator, fresh, confidence):
        actor = self.steer.actor
        past = self.steer.previous
        result = self.steer(controls, generator, fresh, confidence)
        draw = self.steer.decoder.decoder
        patches, flow, index, age = actor.extra
        # With the sampled plan, old actions and hard routing fixed, all
        # steering corrections to the raw distribution are additive constants.
        fields = dict(patches=patches, flow=flow, rgb=actor.rgb, index=index, age=age,
                      past=past, fresh=fresh, confidence=confidence, point=actor.point,
                      params=draw.params, raw=draw.sample, bias=draw.params-torch.cat(controls, -1))
        if self.steer.head.scope is not None:
            fields['eligible'] = self.steer.eligible
        for key, tensor in fields.items():
            if key not in self.data:
                self.data[key] = tensor.new_empty((self.steps, *tensor.shape))
            self.data[key][self.t].copy_(tensor)
        self.t += 1
        return result

    def finish(self, ticks):
        if self.t != self.steps:
            raise RuntimeError('incomplete PPO rollout')
        _, _, mean, value, sample, renew = self.steer.trajectory()
        return dict(self.data, mean=mean, value=value, sample=sample, renew=renew,
                    valid=torch.arange(4, device=mean.device) < ticks[..., None])


def boundaries(fresh):
    """Pack lives from one world in time order. The GRU still sees the entire match."""
    t = torch.arange(len(fresh), device=fresh.device)
    starts = torch.where(fresh, t, 0)
    pos = (t-starts.cummax(0).values)[None]
    cuts = torch.nonzero(fresh).flatten()
    ends = torch.cat((cuts, cuts.new_tensor([len(fresh)]))).int()*4
    return ends, pos


class JointPolicy(nn.Module):
    def __init__(self, actor, temporal):
        super().__init__()
        self.policy = actor.model.net
        self.local = actor.head
        self.temporal = temporal
        self.calibration = actor.calibration
        self.threshold = actor.threshold
        self.scale = actor.logit_scale
        self.preference = actor.preference
        # Evaluation mode keeps batch-norm statistics identical between a
        # single live frame and a packed replay. The affine weights learn.
        self.eval().requires_grad_(True)

    def groups(self, args):
        return [
            dict(name='transformer', lr=args.backbone_lr,
                 params=[p for k, p in self.policy.named_parameters() if not k.startswith('chunk.')]),
            dict(name='actions', lr=args.action_lr, params=list(self.policy.chunk.parameters())),
            dict(name='local', lr=args.local_lr, params=list(self.local.parameters())),
            dict(name='temporal', lr=args.lr, params=[p for k,p in self.temporal.named_parameters()
                                                      if not k.startswith('scope.')]),
        ]

    def forward(self, row, bc=None):
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            h = self.policy.observe(row['patches'][None], None, None, motion=row['flow'][None],
                                    packed=boundaries(row['fresh']))[0].float()
            image = self.local(row['rgb'])
        # The argmax, hard branch gates and repeat durations are part of the
        # collected trajectory. Recompute the continuous features with gradients.
        score, point = self.local.read(image, index=row['index'])
        local = self.local.chunk(self.local.features(point))
        local = self.calibration.apply(local, point, row['age'])
        local = (local[0], *(z*self.scale for z in local[1:]))
        base = self.policy.chunk(h)
        local, score = self.calibration.select(local, base, row['point'], score, self.threshold)
        active = row['confidence'] > self.threshold
        controls = tuple(torch.where(active[:, None, None], a, b) for a, b in zip(local, base))
        x = inputs(point, score, controls, row['past'], row['fresh'], active)
        mean, value, _ = self.temporal(h[:, None], x[:, None])
        params = torch.cat(controls, -1) + row['bias']
        if self.temporal.scope is not None:
            visual = self.temporal.scope(row['patches'])
            params[..., -1] = self.temporal.scope.logits(visual, row['eligible'])
        with torch.no_grad():
            choice = self.local.choose(image, self.preference, self.threshold)
            changed = ((choice != row['index']) & active) | ((score > self.threshold) != active)
        imitation = h.new_zeros(())
        if bc is not None:
            patches, flow, truth = bc
            with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
                demo = self.policy.observe(patches, None, None, motion=flow)
            imitation = self.policy.chunk.loss(demo.float(), truth[..., :2], truth.long(),
                                               torch.ones_like(truth[..., 0], dtype=torch.bool))
        result = params, mean[:, 0], value[:, 0], changed, imitation
        if self.temporal.scope is not None:
            return (*result, F.binary_cross_entropy_with_logits(visual, row['scope_target']))
        return result


@torch.no_grad()
def pro_reference(model, data):
    """Replay the same frozen visual patches and life resets through raw BC once."""
    outputs = []
    for i in range(data['fresh'].shape[1]):
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            h = model.observe(data['patches'][:,i][None], None, None, motion=data['flow'][:,i][None],
                              packed=boundaries(data['fresh'][:,i]))[0]
        outputs.append(torch.cat(model.chunk(h.float()), -1))
    return torch.stack(outputs, dim=1)


def human_kl(params, reference, valid, hold):
    """Conditional KL per executed tick with a one-degree common camera scale.

    Compare the selected policy after steering, conditioning on the sampled
    residual. The separately supervised scope head has no BC counterpart.
    """
    def unpack(x):
        return x[..., :-1].split((2,3,3,6), -1)
    distance = kl(unpack(params), unpack(reference), 1., 1., hold)
    return (distance*valid).sum()/valid.sum().clamp_min(1)


def joint_ratio(row, params, mean, decoder, noise):
    """Conditional action probability every decision, plus the plan only on renewal."""
    old = row['params'].split((2, 3, 3, 7), -1)
    new = params.split((2, 3, 3, 7), -1)
    scales = decoder.sigma, decoder.temp, decoder.hold
    delta = logp(new, row['raw'], *scales)-logp(old, row['raw'], *scales)
    action = (delta*row['valid']).sum(-1)
    distance = (kl(old, new, *scales)*row['valid']).sum(-1)
    old_mean, sample = row['mean'], row['sample']
    weight = row['renew']*(.5/noise**2)
    plan = ((sample-old_mean).square()-(sample-mean).square()).sum(-1)
    return action+weight*plan, distance+weight*(mean-old_mean).square().sum(-1)


def camera_excess(row, params):
    """Penalize backtracking in 250 ms of conditional mean controls.

    The sampled plan is fixed here, just as in the likelihood calculation.
    Compare length and displacement in (yaw, pitch, small time increment)
    so a constant velocity gives zero even at rest, with finite gradients.
    No smoothing, exploration noise or padding can hide a reversal.
    """
    steps = 4
    valid = row['valid'].all(-1).unfold(0, steps, 1).all(-1)
    valid = valid & ~row['fresh'][1:].unfold(0, steps-1, 1).any(-1)
    v = params[..., :2].float()
    length = (v.square().sum(-1)+.025**2).sqrt().sum(-1).unfold(0, steps, 1).sum(-1)
    delta = v.sum(1).unfold(0, steps, 1).sum(-1)
    chord = (delta.square().sum(-1)+(.025*steps*v.size(1))**2).sqrt()
    loss = torch.log1p((length-chord).clamp_min(0.))
    return (loss*valid).sum()/valid.sum().clamp_min(1)


@torch.no_grad()
def demonstration(replay, env, model):
    rgb, flow, truth = replay.draw(env)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        patches = model.patches(rgb.flatten(0, 1)).unflatten(0, rgb.shape[:2])
    return patches, flow, truth


def update_joint(args, net, opt, data, advantage, target, step, decoder, demo):
    # cuDNN needs training workspaces for GRU backward. Keep RGB BatchNorm
    # in evaluation mode, exactly as it was during collection.
    net.module.temporal.train()
    order = torch.Generator(device='cpu').manual_seed(1341+step*71+dist.get_rank())
    metrics = []
    stopped = False
    rejected = 0
    for epoch in range(args.epochs):
        for ids in torch.randperm(args.worlds, generator=order).split(args.batch):
            opt.zero_grad(set_to_none=True)
            rows = []
            for i, world in enumerate(ids.tolist()):
                # Backpropagate one entire world at a time. DDP synchronizes only
                # once per minibatch, after the last world's backward pass.
                last = i+1 == args.batch
                with nullcontext() if last else net.no_sync():
                    row = {key: v[:, world] for key, v in data.items()}
                    params, mean, value, changed, bc, *aux = net(row, demo() if last and args.bc else None)
                    diff, distance = joint_ratio(row, params, mean, decoder, args.noise)
                    ratio = diff.clamp(-10., 10.).exp()
                    a = advantage[:, world]
                    surrogate = torch.minimum(ratio*a, ratio.clamp(.8, 1.2)*a)
                    critic = F.smooth_l1_loss(value, target[:, world])
                    # The policy includes a hard switch. Cap the influence of
                    # outliers at a switch, and monitor their frequency separately.
                    anchor = .5*(mean.square().sum(-1)*row['renew']).mean()
                    loss = -surrogate.mean()+.3*critic+args.anchor*anchor+.1*distance.clamp_max(1.).mean()
                    if args.camera_prior:
                        loss = loss + args.camera_prior*camera_excess(row, params)
                    prior = params.new_zeros(())
                    if args.pro_kl:
                        prior = human_kl(params, row['pro'], row['valid'], decoder.hold)
                        loss = loss + args.pro_kl*prior
                    if aux:
                        loss = loss + .12*aux[0]
                    (loss/args.batch+args.bc*bc).backward()
                    with torch.no_grad():
                        rows.append(torch.stack([distance.mean(), ((ratio-1).abs()>.2).float().mean(),
                                                 changed.float().mean(), critic, bc*args.batch,
                                                 (distance>.02).float().mean(), prior]))
            stats = torch.stack(rows).mean(0)
            dist.all_reduce(stats, op=dist.ReduceOp.AVG)
            if not torch.isfinite(stats).all():
                raise RuntimeError(f'nonfinite joint replay: {stats.tolist()}')
            if not metrics:
                initial = stats.tolist()
                if initial[0] > .01 or initial[5] > .05 or initial[2] > .02:
                    # Single-device trials sample only four worlds per batch.
                    # Discard one anomalous batch without updating any weights.
                    # Require an independent batch to pass the same check.
                    if args.single_gpu and args.client_profile and not rejected and args.worlds>args.batch:
                        rejected += 1
                        print('Discarded first replay minibatch',initial,flush=True)
                        continue
                    raise RuntimeError(f'failed online/replay agreement: {initial}')
            if stats[0].item() > .045:
                stopped = True
                break
            norms = []
            for group in opt.param_groups:
                norm = nn.utils.clip_grad_norm_(group['params'], .8, error_if_nonfinite=True)
                norms.append(norm)
            opt.step()
            metrics.append(torch.cat((stats, torch.stack(norms))))
        if stopped:
            break
    result = torch.stack(metrics).mean(0).tolist()
    return dict(updates=len(metrics), stopped=stopped, rejected=rejected, kl=result[0], clipped=result[1],
                changed=result[2], critic=result[3], bc_loss=result[4], replay_kl=initial[0],
                replay_outliers=initial[5], peak_gib=round(torch.cuda.max_memory_allocated()/2**30, 2),
                pro_kl=result[6], grad={g['name']: n for g, n in zip(opt.param_groups, result[7:])})
