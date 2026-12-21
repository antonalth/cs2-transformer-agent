"""End-to-end recurrent PPO over ordered pixel sequences from a whole team."""
import numpy as np
import torch
import torch.distributed as dist
from torch import nn
import torch.nn.functional as F

from .decoder import logp, kl
from .fast import capture, Vision
from .motion import Motion
from .rl_pilot import VISION, MODEL, load, labels, pack, BITS, split_status
from .round_policy import DECODER, advantages, checkpoint_path, restore

SCALES = (DECODER.sigma, DECODER.temp, DECODER.hold)


def sequence_mask(boundary, reset, capacity):
    """Match the actor's ring, including partial wraps, resets and within-frame causality."""
    b, t = reset.shape
    if t > capacity:
        raise ValueError('replay segment exceeds history capacity')
    device = reset.device
    step = torch.arange(t, device=device)[None]
    group = reset.long().cumsum(1)
    last = torch.where(reset, step, -boundary[:, None]).cummax(1).values
    pos = step - last
    slots = torch.arange(capacity, device=device)[None]
    prev = boundary[:, None] - 1
    old = prev - (prev-slots) % capacity
    prefix = ((old[:, None] >= 0) & (pos[:, :, None] - old[:, None] < capacity)
              & (group[:, :, None] == 0))
    same = group[:, :, None] == group[:, None, :]
    def tokens(mask):
        return mask.repeat_interleave(4, 1).repeat_interleave(4, 2)
    mask = torch.cat((tokens(prefix), tokens(same).tril()), dim=-1)
    return mask[:, None], pos


class Network(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        from transformers import AutoModel

        self.net = load(MODEL)
        # Eval mode disables stochastic image augmentations. Gradients are
        # enabled during learning, including the ViT patch embedding.
        self.encoder = AutoModel.from_pretrained(VISION, local_files_only=True,
                                                 attn_implementation='sdpa').cuda().eval()
        self.normalization = Vision(self.encoder)
        saved = torch.load(checkpoint_path(checkpoint), weights_only=True, map_location='cpu')
        if 'vision' in saved:
            self.encoder.load_state_dict(saved['vision'])
            self.net.load_state_dict(saved['policy'])
        else:
            restore(self.net, saved)
        for block in self.net.blocks:
            block.packed_decode = True
        self.eval().requires_grad_(True)

    def patches(self, rgb):
        norm = self.normalization
        x = ((rgb.float()/255. - norm.mean)/norm.std).permute(0, 3, 1, 2)
        return self.encoder(pixel_values=x).last_hidden_state[:, 5:].bfloat16()

    def sequence(self, rgb, flow, prefix=None, reset=None):
        b, t = rgb.shape[:2]
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            patches = self.patches(rgb.flatten(0, 1)).unflatten(0, (b, t))
            kv, packed = None, None
            if prefix is not None:
                kv, counter = prefix
                packed = sequence_mask(counter, reset, self.net.c.context)
            h = self.net.observe(patches, None, None, motion=flow, packed=packed, prefix=kv)
        return h.float()


class Actor:
    @torch.no_grad()
    def __init__(self, model, rgb):
        self.model, self.rgb = model, rgb
        self.cache = model.net.new_cache(len(rgb), torch.bfloat16)
        self.reset = torch.ones(len(rgb), dtype=torch.bool, device=rgb.device)
        self.motion = Motion(rgb.device, len(rgb), grid=True)
        for _ in range(3):
            self.step()
        self.decide = capture(self.step)
        self.reset.fill_(True)
        self.cache[1].zero_()

    def step(self):
        flow = self.motion.live(self.rgb, self.reset)
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            p = self.model.patches(self.rgb)
            h, _ = self.model.net.features(p[:, None], flow, self.cache, self.reset)
        self.reset.zero_()
        return h[:, 0].float(), flow[:, 0]

    def controls(self):
        h, _ = self.decide()
        return self.model.net.chunk(h)


class Replay:
    def __init__(self, path, env, seed):
        with np.load(path, allow_pickle=False) as z:
            self.scene, self.hud, raw, buttons = (z[k] for k in ('scene', 'hud', 'mouse', 'buttons'))
        self.rng = np.random.default_rng(seed)
        self.size = min(8, env.n//self.scene.shape[1])
        self.motion = Motion('cuda', self.size, grid=True)
        bits = ((buttons[..., None] >> np.asarray(BITS, np.uint64)) & 1).astype(bool)
        raw = torch.from_numpy(raw)
        self.action = torch.cat([raw, pack(labels(raw, torch.from_numpy(bits)))[..., 2:]], -1)
        if not torch.isfinite(self.action).all():
            raise ValueError('invalid BC example')

    @torch.no_grad()
    def draw(self, env):
        idx = self.rng.integers(len(self.scene), size=self.size)
        length = self.scene.shape[1]
        extra, items = split_status(torch.tensor(self.hud[idx], device='cuda'))
        rgb = env.renderer(torch.tensor(self.scene[idx], device='cuda').flatten(0, 1),
                           sequence=length, items=items)
        rgb = env.display(rgb, extra=extra).unflatten(0, (self.size, length))
        fresh = torch.ones(self.size, device='cuda', dtype=torch.bool)
        flows = []
        for image in rgb.unbind(1):
            flows.append(self.motion.live(image, fresh))
            fresh.zero_()
        return rgb, torch.cat(flows, 1), self.action[idx].cuda()


def normalize_advantages(adv, used, distributed):
    """Return a globally standardized advantage and the mean active count per rank."""
    counts = torch.stack((used.sum(), (adv * used).sum()))
    if distributed:
        dist.all_reduce(counts)
    n = counts[0].clamp_min(1)
    centered = adv - counts[1]/n
    squared = (centered.square()*used).sum()
    if distributed:
        dist.all_reduce(squared)
    return centered/(squared/n + 1e-6).sqrt(), n/(dist.get_world_size() if distributed else 1)


@torch.no_grad()
def average_gradients(module):
    """One collective after all local POVs and BC contributions have accumulated."""
    params = list(module.parameters())
    mask = torch.tensor([p.grad is not None for p in params], device=params[0].device, dtype=torch.int32)
    dist.all_reduce(mask)
    size = dist.get_world_size()
    if ((mask != 0) & (mask != size)).any().item():
        raise RuntimeError('different parameters received gradients on different workers')
    grads = [p.grad for p in params if p.grad is not None]
    flat = torch.cat([g.reshape(-1) for g in grads])
    dist.all_reduce(flat)
    flat.div_(size)
    for grad, source in zip(grads, flat.split([g.numel() for g in grads])):
        grad.copy_(source.view_as(grad))


class Learner:
    def __init__(self, model, args, *, distributed=False):
        self.model = model
        self.distributed = distributed
        self.critic = nn.Sequential(nn.Linear(275, 256), nn.SiLU(), nn.Linear(256, 128),
                                    nn.SiLU(), nn.Linear(128, 1)).cuda()
        self.vopt = torch.optim.AdamW(self.critic.parameters(), lr=5e-4, weight_decay=0.)
        backbone = [p for k, p in model.net.named_parameters() if not k.startswith('chunk.')]
        self.groups = [list(model.encoder.parameters()), backbone, list(model.net.chunk.parameters())]
        self.opt = torch.optim.AdamW([dict(params=g, lr=r) for g, r in zip(self.groups,
            [args.vision_lr, args.backbone_lr, args.head_lr])], weight_decay=.01, fused=True)
        self.args = args

    def update(self, batch, replay):
        prefix, rgb, flow, reset, raw, old_params, ticks, state, reward, done = batch
        used = ticks.any(-1)
        local_active = used.sum()
        with torch.no_grad():
            values = self.critic(state).squeeze(-1)
            # Shared team baseline. In DM the final axis also includes
            # per-player feedback. The critic predicts the roster mean.
            adv = advantages(reward, done[..., None], values[..., None], gamma=.9995, lam=.999)
            target = adv.mean(-1) + values[:-1]
            adv = adv.flatten(1).T
            adv, n = normalize_advantages(adv, used, self.distributed)
            old_lp = logp(old_params.split((2, 3, 3, 7), -1), raw, *SCALES)
        rgb_bc, flow_bc, truth = replay
        # Live single-frame and sequence attention can round differently in
        # bf16. Check replay before the first step, then keep the same mask
        # in every epoch. Never select by the sampled action or its return.
        eligible = used.clone()
        for epoch in range(self.args.epochs):
            value = self.critic(state[:-1]).squeeze(-1)
            vl = F.mse_loss(value, target)
            self.vopt.zero_grad(set_to_none=True)
            vl.backward()
            if self.distributed:
                average_gradients(self.critic)
            nn.utils.clip_grad_norm_(self.critic.parameters(), 1., error_if_nonfinite=True)
            self.vopt.step()
            self.opt.zero_grad(set_to_none=True)
            metrics = torch.zeros(3, device='cuda')
            raw_kl = metrics.new_zeros(())
            # Keep all temporal dependencies within each sequence. Backpropagate
            # one or more POVs at a time to bound ViT activation memory.
            for lo in range(0, len(rgb), self.args.lanes):
                sl = slice(lo, lo + self.args.lanes)
                memory = prefix[0][:, :, sl], prefix[1][sl]
                h = self.model.sequence(rgb[sl], flow[sl], memory, reset[sl])
                new = self.model.net.chunk(h)
                old = old_params[sl].split((2, 3, 3, 7), -1)
                logratio = ((logp(new, raw[sl], *SCALES) - old_lp[sl]) * ticks[sl]).sum(-1)
                ratio = logratio.clamp(-20, 20).exp()
                gain = torch.minimum(ratio*adv[sl], ratio.clamp(.8, 1.2)*adv[sl])
                distance = (kl(new, old, *SCALES)*ticks[sl]).sum(-1)
                if epoch == 0:
                    raw_kl += (distance.detach()*used[sl]).sum()/n
                    eligible[sl] &= distance.detach() <= .02
                weight = eligible[sl].float()/n
                ((.2*distance-gain)*weight).sum().backward()
                with torch.no_grad():
                    metrics += (torch.stack((distance, (ratio-1).abs(), ((ratio-1).abs()>.2).float()))
                                *weight).sum((1, 2))
            if epoch == 0:
                if self.distributed:
                    # Check the worst worker before any actor update.
                    limits = torch.stack((metrics[0], raw_kl, (used & ~eligible).sum()/n))
                    dist.all_reduce(limits, op=dist.ReduceOp.MAX)
                    if not torch.isfinite(limits).all() or limits[0] > .005 or limits[2] > .05:
                        raise RuntimeError(f'distributed recurrent replay failed: {limits.tolist()}')
                first = metrics[0].item()
                unfiltered = raw_kl.item()
                rejected = float((used & ~eligible).sum()/n)
                if rejected > .05 or first > .005 or not np.isfinite(unfiltered):
                    raise RuntimeError(f'recurrent replay failed: KL={first}, rejected={rejected}')
            actor_grad = [torch.stack([p.grad.norm() for p in group if p.grad is not None]).norm()
                          for group in self.groups]
            hidden = self.model.sequence(rgb_bc, flow_bc)
            bc = self.model.net.chunk.loss(hidden, truth[..., :2], truth.long(),
                                          torch.ones_like(truth[..., 0], dtype=torch.bool))
            (self.args.bc * bc).backward()
            if self.distributed:
                average_gradients(self.model)
            nn.utils.clip_grad_norm_(self.model.parameters(), .5, error_if_nonfinite=True)
            self.opt.step()
        return dict(kl_start=first, raw_kl_start=unfiltered, rejected_fraction=rejected,
                    kl=metrics[0].item(), ratio_error=metrics[1].item(),
                    clipped=metrics[2].item(), bc_loss=bc.item(), value_mse=vl.item(),
                    rl_grad=torch.stack(actor_grad).tolist(), active=int(local_active))
