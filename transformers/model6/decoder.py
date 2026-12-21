"""Single decoder for native four-tick continuous heads, including PPO likelihoods."""

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class Decoder:
    sigma: float = 0.16
    temp: float = 1.0
    hold: str = 'none'

    @classmethod
    def from_checkpoint(cls, saved):
        cfg = saved['args']
        return cls(cfg['sigma'], cfg['temp'], cfg.get('hold', 'none'))

    def __post_init__(self):
        if not (
            math.isfinite(self.sigma) and math.isfinite(self.temp) and self.sigma >= 0 and self.temp >= 0
        ):
            raise ValueError('invalid decoder scale')
        if self.hold not in ('none', 'move', 'all'):
            raise ValueError('unknown hold mode')

    def draw(self, params, generator=None, *, movement_noise=None):
        """Raw action for PPO. Draw a held discrete choice once at the first tick."""
        xy, a, b, flags = params
        if not self.temp:
            axes = torch.stack((a.argmax(-1), b.argmax(-1)), -1)
            buttons = flags > 0
        else:
            noise = [torch.empty_like(x).exponential_(generator=generator).log() for x in (a,b)]
            if movement_noise is not None:
                noise = movement_noise(noise)
            axes = torch.stack([(x / self.temp - n).argmax(-1) for x,n in zip((a,b),noise,strict=True)],-1)
            xy = xy + self.sigma * torch.randn(
                xy.shape, device=xy.device, dtype=xy.dtype, generator=generator
            )
            buttons = (
                torch.rand(flags.shape, device=flags.device, generator=generator)
                < (flags / self.temp).sigmoid()
            )
        if self.hold != 'none':
            axes = axes[..., :1, :].expand_as(axes)
        if self.hold == 'all':
            buttons = buttons[..., :1, :].expand_as(buttons)
        return torch.cat((xy, axes, buttons), -1)

    def __call__(self, params, generator=None):
        return execute(self.draw(params, generator))


def execute(raw):
    return torch.cat((raw[..., :2].clamp(-30, 30), raw[..., 2:]), -1).contiguous()


def combine(mouse, movement, buttons, hold):
    # Held actions are one draw, even when the episode ends partway through the chunk.
    if hold != 'none':
        first = torch.arange(mouse.shape[-1], device=mouse.device) == 0
        movement = movement * first
        if hold == 'all':
            buttons = buttons * first
    return mouse + movement + buttons


def logp(par, u, sigma, temp, hold="none"):
    xy, a, b, flags = par
    # The Gaussian normalizer is constant in all ratios (fixed sigma).
    out = -0.5 * ((u[..., :2] - xy) / sigma).square().sum(-1)
    movement = torch.zeros_like(out)
    for i, x in enumerate((a, b)):
        movement = movement + (x / temp).log_softmax(-1).gather(-1, u[..., 2 + i : 3 + i].long()).squeeze(-1)
    buttons = -F.binary_cross_entropy_with_logits(flags / temp, u[..., 4:], reduction='none').sum(-1)

    return combine(out, movement, buttons, hold)


def kl(p, q, sigma, temp, hold="none"):
    """Exact KL(p || q) per tick for the independent latent action distributions."""
    out = 0.5 * ((p[0] - q[0]) / sigma).square().sum(-1)
    movement = torch.zeros_like(out)
    for x, y in zip(p[1:3], q[1:3]):
        x, y = x / temp, y / temp
        movement = movement + (x.softmax(-1) * (x.log_softmax(-1) - y.log_softmax(-1))).sum(-1)
    x, y = p[3] / temp, q[3] / temp
    buttons = (x.sigmoid() * (x - y) - F.softplus(x) + F.softplus(y)).sum(-1)

    return combine(out, movement, buttons, hold)
