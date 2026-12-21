"""Last-block PPO replay with exactly the same long visual history as the sampler."""
from copy import deepcopy

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .decoder import Decoder, logp, kl
from .rl_pilot import Features, OUT, labels, pack, BITS, split_status

DECODER = Decoder(hold='move')
ARMS = ('round', 'mixed', 'temporal', 'replay')


def checkpoint_path(name):
    """Accept legacy pilot names and persistent run/milestone identifiers."""
    parts = name.split('/')
    if len(parts) == 1 and name.isidentifier():
        return OUT / f'{name}.pt'
    if (len(parts) == 2 and parts[0].isidentifier()
            and (parts[1].isdecimal() or parts[1] == 'smoke')):
        return OUT / 'persistent' / f'{name}.pt'
    raise ValueError('expected a pilot name or a run/milestone')


def restore(net, saved):
    net.chunk.load_state_dict(saved['head'])
    if 'temporal' in saved:
        temporal_modules(net).load_state_dict(saved['temporal'])


class RoundActor(Features):
    """Tap only the final decision token. All Q/K/V weights stay fixed.

    Consequently both the cyclic cache and this token's attention result stay
    valid after each optimizer step, even when changing the output projection.
    """
    def __init__(self, net, vision, rgb):
        def residual(module, inputs):
            self.x = inputs[0][:, -1].contiguous()

        def attended(module, inputs):
            self.attn = inputs[0][:, -1].contiguous()

        a = net.blocks[-1].register_forward_pre_hook(residual)
        b = net.blocks[-1].proj.register_forward_pre_hook(attended)
        try:
            super().__init__(net, vision, rgb)
        finally:
            a.remove()
            b.remove()

    def step(self):
        flow = self.motion.live(self.rgb, self.reset)
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            patches = self.vision(self.rgb).bfloat16()
            h, _ = self.model.features(patches[:, None], flow, self.cache, self.reset)
        self.reset.zero_()
        return h[:, 0].float(), self.x, self.attn, patches, flow[:, 0]


def temporal_modules(net):
    last = net.blocks[-1]
    return nn.ModuleList([last.proj, last.up, last.down])


def finish(net, inputs):
    x, attn, patches, motion = inputs
    with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
        h = net.final(net.blocks[-1].finish(x, attn))
        f = net.vis_norm(patches) + net.position
        h = h + net.regions.out(net.regions.read(h, f).flatten(1))
        return (h + net.motion_proj(motion)).float()


@torch.no_grad()
def replay_clips(env, actor):
    """Replay the recorded pixels and controls together. No simulated transition labels."""
    with np.load(OUT / 'rounds.npz') as z:
        scene, hud, raw, buttons = (z[k] for k in ('scene', 'hud', 'mouse', 'buttons'))
    n, length = scene.shape[:2]
    if n % env.n or env.n % length:
        raise ValueError('BC bank must contain complete batches')
    data = []
    for start in range(0, n, env.n):
        images = []
        for i in range(start, start + env.n, env.n // length):
            sl = slice(i, i + env.n // length)
            extra, items = split_status(torch.tensor(hud[sl], device='cuda'))
            rgb = env.renderer(torch.tensor(scene[sl], device='cuda').flatten(0, 1),
                               sequence=length, items=items)
            images.append(env.display(rgb, extra=extra).unflatten(0, (-1, length)))
        actor.reset.fill_(True)
        for frame in torch.cat(images).unbind(1):
            env.rgb.copy_(frame)
            data.append(tuple(v.clone() for v in actor.decide()[1:]))
    # The cache was collected in batch, time, lane order.
    bank = [torch.cat(parts) for parts in zip(*data)]
    bits = ((buttons[..., None] >> np.asarray(BITS, np.uint64)) & 1).astype(bool)
    mouse = torch.tensor(raw, device='cuda')
    keys = pack(labels(mouse, torch.from_numpy(bits).cuda()))[..., 2:]
    target = torch.cat((mouse, keys), -1).unflatten(0, (-1, env.n)).transpose(1, 2).flatten(0, 2)
    if not torch.isfinite(target).all():
        raise ValueError('nonfinite BC label')
    print('BC replay frames', len(target))
    return bank, target


def advantages(reward, terminal, value, gamma=.999, lam=.995):
    # Every transition exists, even after an individual player's actions end.
    # Mask actor loss separately. A time segment ends with a live value estimate.
    cont = (~terminal).float()
    delta = reward + gamma * cont * value[1:] - value[:-1]
    result = torch.empty_like(reward)
    tail = 0.
    for t in reversed(range(len(delta))):
        tail = delta[t] + gamma * lam * cont[t] * tail
        result[t] = tail
    return result


def loss_weights(used, kinds):
    """Give equally sized scenario groups the same influence despite different survival rates."""
    count = torch.zeros(5, device=used.device)
    count.scatter_add_(0, kinds, used.float().sum(0))
    return used.float() / count[kinds].clamp_min(1) / (count > 0).sum().clamp_min(1)


class Learner:
    def __init__(self, net, args, replay):
        self.net, self.args, self.replay = net, args, replay
        self.temporal = args.arm in ('temporal', 'replay')
        self.tail = temporal_modules(net)
        self.reference = deepcopy(net.chunk).requires_grad_(False)
        self.critic = nn.Sequential(nn.Linear(net.c.width + 98, 256), nn.SiLU(),
                                    nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 1)).cuda()
        self.vopt = torch.optim.AdamW(self.critic.parameters(), lr=1e-3, weight_decay=0.)
        net.chunk.requires_grad_(True)
        groups = [dict(params=net.chunk.parameters(), lr=args.lr)]
        if self.temporal:
            self.tail.requires_grad_(True)
            groups.append(dict(params=self.tail.parameters(), lr=args.temporal_lr))
        self.params = [p for p in net.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(groups, weight_decay=0.)
        self.rng = torch.Generator(device='cuda').manual_seed(args.seed + 11)

    def update(self, batch, kinds, unfreeze):
        features, privileged, raw, events = batch
        h, *inputs = features
        terminal = events[..., 1].bool()
        ticks = torch.arange(4, device='cuda') < events[..., :1]
        used = ticks.any(-1)
        weight = loss_weights(used, kinds)
        x = torch.cat((F.layer_norm(h, (h.size(-1),)), privileged), -1)
        with torch.no_grad():
            v = self.critic(x).squeeze(-1)
            adv = advantages(events[..., 2], terminal, v)
            target = v[:-1] + adv
            adv = adv - (adv * weight).sum()
            adv = adv / ((adv.square() * weight).sum() + 1e-6).sqrt()
            h = h[:-1].flatten(0, 1)
            old = self.net.chunk(h)
            prior = self.reference(h)
            raw = raw.flatten(0, 1)
            ticks, weight, adv = ticks.flatten(0, 1), weight.flatten(), adv.flatten()
            scales = (DECODER.sigma, DECODER.temp, DECODER.hold)
            initial = logp(old, raw, *scales)
            inputs = [part[:-1].flatten(0, 1) for part in inputs]
        training_tail = self.temporal and unfreeze
        for epoch in range(3):
            value = self.critic(x[:-1]).squeeze(-1)
            vl = F.mse_loss(value, target)
            self.vopt.zero_grad(set_to_none=True)
            vl.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(), 1., error_if_nonfinite=True)
            self.vopt.step()
            self.opt.zero_grad(set_to_none=True)
            bc = h.new_zeros(())
            metrics = h.new_zeros(3)
            # Accumulate one PPO gradient over the complete ordered rollout.
            # Only the readout following frozen causal attention is trainable.
            size = 512 if training_tail else len(h)
            for i in range(0, len(h), size):
                sl = slice(i, i + size)
                latent = finish(self.net, [z[sl] for z in inputs]) if training_tail else h[sl]
                new = self.net.chunk(latent)
                ratio = ((logp(new, raw[sl], *scales) - initial[sl])*ticks[sl]).sum(-1).exp()
                gain = torch.minimum(ratio*adv[sl], ratio.clamp(.8, 1.2)*adv[sl])
                def distance(base):
                    return (kl(new, tuple(p[sl] for p in base), *scales)*ticks[sl]).sum(-1)
                moving = distance(old)
                anchor = distance(prior)
                loss = ((-gain + .2*moving + .005*anchor)*weight[sl]).sum()
                loss.backward()
                with torch.no_grad():
                    metrics += (torch.stack((moving, anchor, ((ratio-1).abs() > .2).float()))
                                * weight[sl]).sum(1)
            if self.replay:
                bank, actions = self.replay
                idx = torch.randint(len(actions), (256,), generator=self.rng, device=h.device)
                with torch.set_grad_enabled(training_tail):
                    recovered = finish(self.net, [z[idx] for z in bank])
                truth = actions[idx]
                bc = self.net.chunk.loss(recovered, truth[..., :2], truth.long(),
                                         torch.ones_like(truth[..., 0], dtype=torch.bool))
                (.05 * bc).backward()
            nn.utils.clip_grad_norm_(self.params, .5, error_if_nonfinite=True)
            self.opt.step()
        return dict(zip(('kl', 'head_kl', 'clipped', 'value_mse', 'bc_loss'),
                        torch.cat((metrics, vl.detach()[None], bc.detach()[None])).tolist()))
