"""Spatial readout for the frozen simulator vision encoder. No world data in the actor."""
import torch
from torch import nn
import torch.nn.functional as F

from .teacher import Chunk
from .team_policy import Actor


def grid(step):
    y, x = torch.meshgrid(torch.arange(240//step), torch.arange(320//step), indexing='ij')
    return (torch.stack((x, y), -1).flatten(0, 1) + .5)*step


def conv(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU())


class Local(nn.Module):
    """Retain the patch grid for short-range decisions the global token averages away."""
    def __init__(self, context=False, pixels=False):
        super().__init__()
        self.pixels, self.stride = pixels, 8 if pixels else 16
        self.register_buffer('centers', grid(self.stride))
        if pixels:
            self.project = nn.Sequential(conv(3, 24, 2), conv(24, 40, 2), conv(40, 48),
                                         conv(48, 64, 2), conv(64, 64))
            self.context = nn.Sequential(nn.Linear(64, 64), nn.Tanh())
            self.spatial = nn.Sequential(conv(64, 64), conv(64, 64), conv(64, 64), nn.Conv2d(64, 4, 1))
        else:
            self.project = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, 96), nn.SiLU())
            # Bottom HUD patches include the player's team colour in the RGB image.
            self.context = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, 96), nn.Tanh()) if context else None
            self.spatial = nn.Sequential(nn.Conv2d(96, 96, 3, padding=1), nn.GroupNorm(8, 96), nn.SiLU(),
                                         nn.Conv2d(96, 64, 3, padding=1), nn.SiLU(), nn.Conv2d(64, 4, 1))
        self.embed = nn.Sequential(nn.Linear(3, 96), nn.SiLU(), nn.Linear(96, 96))
        self.chunk = Chunk(96)

    def forward(self, patches):
        if self.pixels:
            h = self.project((patches.permute(0, 3, 1, 2).float()-127.5)/64)
            tint = self.context(h[:, :, -2:, 13:27].mean((-1, -2)))
            h = h*(1+tint[:, :, None, None])
        else:
            h = self.project(patches)
            if self.context is not None:
                h = h*(1+self.context(patches[:, 286:294].mean(1, keepdim=True)))
            h = h.transpose(1, 2).reshape(-1, 96, 15, 20)
        return self.spatial(h).float().flatten(2).transpose(1, 2)

    def choose(self, output, preference=None, threshold=0.):
        logits = output[..., 0]
        score, index = logits.max(dim=-1)
        if preference is not None:
            # Keep the original confidence test. Only break competition between
            # positive patches, without disturbing the pooled location estimate.
            rank = (logits-preference).masked_fill(logits <= threshold, -torch.inf)
            index = torch.where(score > threshold, rank.argmax(-1), index)
        return index

    def read(self, output, preference=None, threshold=0., *, index=None):
        if index is None:
            index = self.choose(output, preference, threshold)
        score = output[..., 0].gather(1, index[:, None]).squeeze(1)
        if self.context is not None:
            # Several neighboring patches predict the same point. Combine only
            # their estimates, avoiding global averages between separate objects.
            raw = output[..., 1:]
            xy = self.centers + self.stride*raw[..., :2]
            close = (self.centers-self.centers[index, None]).abs().amax(-1) <= self.stride
            w = (output[..., 0]*2).masked_fill(~close, -1e4).softmax(-1)
            return score, (torch.cat((xy, raw[..., 2:]), -1)*w[..., None]).sum(1)
        item = output.gather(1, index[:, None, None].expand(-1, 1, 4)).squeeze(1)
        xy = self.centers[index] + 16*item[:, 1:3]
        return score, torch.cat((xy, item[:, 3:]), -1)

    @staticmethod
    def inputs(xy, depth):
        return torch.cat((xy, torch.log2(depth.clamp_min(1.)/512)), -1)

    def features(self, point):
        # Coordinates are in image pixels. Learn the complete four-control mapping.
        xy = (point[:, :2] - self.centers.mean(0))/16
        return self.embed(torch.cat((xy, point[:, 2:]), -1))

    def loss(self, output, labels, actions, ticks):
        # Overlapping annotations use the closest patch center, without requiring
        # the reference controller's choice to be visible to supervise perception.
        offset = (labels[:, None, :, :2]-self.centers[None, :, None])/self.stride
        distance = offset.abs().amax(-1).masked_fill(labels[:, None, :, 2] <= 0, 100.)
        nearest, which = distance.min(-1)
        truth = labels.gather(1, which[..., None].expand(-1, -1, 4))
        delta = (truth[..., :2]-self.centers)/self.stride
        positive = nearest < .8
        logits = output[..., 0]
        sign = torch.where(positive, -logits, logits)
        count = positive.sum().clamp_min(1)
        classify = (F.softplus(sign)*sign.sigmoid().square()).sum()/count
        expected = self.inputs(delta, truth[..., 2:3])
        error = F.smooth_l1_loss(output[..., 1:], expected, beta=.1, reduction='none')
        location = (error.sum(-1)*positive).sum()/count
        # Only learn the local branch on frames explaining the recorded action.
        # Ground truth locations supervise this small head, never used at rollout.
        selected = (labels*labels[..., 3:4]).sum(1)
        live = (torch.arange(4, device=output.device) < ticks[:, None]) & (selected[:, 3:] > 0)
        code = self.features(self.inputs(selected[:, :2], selected[:, 2:3]))
        bc = self.chunk.loss(code, actions[..., :2], actions.long(), live)
        return classify, location, bc


class Calibration:
    """Linear residual on image features, optionally one candidate per training world."""
    width = 11

    def __init__(self, weights, gate=None):
        if weights.ndim != 2 or weights.shape[1] != self.width or not torch.isfinite(weights).all():
            raise ValueError('bad visual calibration matrix')
        self.weights = weights
        self.gate = gate
        self.age = None

    def __call__(self, controls, point, score, reset, threshold):
        if self.age is None:
            self.age = torch.zeros_like(score)
        self.age.masked_fill_(reset | (score <= threshold), 0.)
        out = self.apply(controls, point, self.age)
        self.age.add_(1/16).clamp_max_(1.)
        return out

    def apply(self, controls, point, age):
        x, y, d = point.unbind(-1)
        p, q, b, scale, side, walk, action, secondary, range_bias, age_bias, speed_bias = self.weights.unbind(-1)
        speed = controls[0].mean(1).norm(dim=1).clamp_max(3.)
        action = action + range_bias*d.clamp(-2, 2) + age_bias*(age-.5) + speed_bias*speed
        dx = p*((x-160)/16).clamp(-2, 2)
        dy = q*((y-120)/16).clamp(-2, 2) + b + scale*torch.exp2(-d.clamp(-2, 3))
        delta = torch.stack((dx, dy), -1).clamp(-3, 3)
        _, a, f, flags = controls
        a = a.clone()
        f = f.clone()
        flags = flags.clone()
        a[..., 0] -= side[:, None]
        f[..., 1] += walk[:, None]
        flags[..., 5] += action[:, None]
        flags[..., 1] += secondary[:, None]
        return (controls[0]+delta[:, None], a, f, flags)

    def select(self, local, base, point, score, threshold):
        if self.gate is None:
            return local, score
        # Two independent thresholds on estimated visual depth. Hand back
        # movement first, then the whole decision for very distant features.
        walk, ignore = self.gate
        far = point[:, 2] > walk
        local = (local[0], *(torch.where(far[:, None, None], b, a)
                             for a, b in zip(local[1:3], base[1:3])), local[3])
        return local, score.masked_fill(point[:, 2] > ignore, threshold)


class LocalActor(Actor):
    def __init__(self, model, rgb, head, threshold, logit_scale=1., calibration=None, focus=0., record=False):
        self.record = record
        self.head, self.threshold = head, threshold
        self.logit_scale = logit_scale
        self.calibration = calibration
        self.preference = None
        if focus:
            self.preference = focus*(head.centers-head.centers.mean(0)).norm(dim=-1)/80
        super().__init__(model, rgb)

    def step(self):
        flow = self.motion.live(self.rgb, self.reset)
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            p = self.model.patches(self.rgb)
            h, _ = self.model.net.features(p[:, None], flow, self.cache, self.reset)
            output = self.head(self.rgb if self.head.pixels else p)
        index = self.head.choose(output, self.preference, self.threshold)
        score, point = self.head.read(output, index=index)
        base = self.model.net.chunk(h[:, 0].float())
        local = self.head.chunk(self.head.features(point))
        if self.record:
            age = self.calibration.age
            age = torch.zeros_like(score) if age is None else age.masked_fill(self.reset | (score <= self.threshold), 0.)
            extra = (p, flow[:, 0], index, age)
        if self.calibration is not None:
            local = self.calibration(local, point, score, self.reset, self.threshold)
        self.reset.zero_()
        if self.logit_scale != 1.:
            local = (local[0], *(x*self.logit_scale for x in local[1:]))
        if self.calibration is not None:
            local, score = self.calibration.select(local, base, point, score, self.threshold)
        use = (score > self.threshold)[:, None, None]
        result = tuple(torch.where(use, x, y) for x, y in zip(local, base)), score, h[:, 0], point
        return (*result, extra) if self.record else result

    def controls(self):
        if self.record:
            controls, self.confidence, self.hidden, self.point, self.extra = self.decide()
        else:
            controls, self.confidence, self.hidden, self.point = self.decide()
        return controls
