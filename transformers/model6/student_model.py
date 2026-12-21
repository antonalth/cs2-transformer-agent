"""Model6.1. Only patch and motion features derived from causal RGB enter the policy."""
import torch
from torch import nn
import torch.nn.functional as F

from .policy import Config, Policy
from .teacher import Chunk
from .decoder import Decoder

VARIANTS = ('global', 'regional', 'perception', 'distilled')


def masked_mean(x, mask):
    return (x*mask).sum()/mask.sum().clamp_min(1)


class Student(Policy):
    def __init__(self, variant, size='small'):
        if variant not in range(len(VARIANTS)):
            raise ValueError(variant)
        sizes = {'small': (512, 8, 8, 2, 1536), 'large': (768, 12, 12, 4, 2048)}
        width, layers, heads, kv, ff = sizes[size]
        super().__init__(Config(width=width, layers=layers, heads=heads, kv=kv, ff=ff,
                                regions=variant > 0, motion=True, grid=True))
        self.size = size
        self.variant = variant
        del self.audio, self.slots, self.head, self.dx, self.dy
        self.chunk = Chunk(self.c.width)
        if variant >= 2:
            self.ego = nn.Linear(self.c.width, 17)
            self.visible = nn.Linear(128, 1)
        if variant == 3:
            self.latent = nn.Linear(self.c.width, 384)

    def features(self, patches, flow, cache=None, reset=None):
        return self.observe(patches, None, None, motion=flow, cache=cache, reset=reset,
                            return_tiles=True)

    def forward(self, patches, flow, cache=None, reset=None, *, decoder=Decoder(temp=0.), generator=None):
        h, _ = self.features(patches, flow, cache, reset)
        return self.chunk.predict(h, decoder, generator)

    def losses(self, batch, turn_weight=1.):
        h, tiles = self.features(batch['patches'], batch['flow'])
        action, live = batch['actions'], batch['live']
        weight = None
        if turn_weight != 1.:
            weight = turn_weights(action[..., :2], live, batch['source'], turn_weight)
        bc = self.chunk.loss(h, action[..., :2], action.long(), live, axis_weight=weight)
        frame = live.any(-1)
        aux = distill = bc.new_zeros(())
        if self.variant >= 2:
            ego = F.smooth_l1_loss(self.ego(h).float(), batch['ego'], beta=.25, reduction='none')
            occupancy = self.visible(tiles).squeeze(-1).float()
            y = batch['tiles'].float()
            binary = F.binary_cross_entropy_with_logits(occupancy, y, reduction='none')*(1+5*y)
            # Spatial labels only exist for counterfactual renders, never for recordings or DAgger.
            known = frame & (batch['source'][:, None] < 3)
            aux = masked_mean(ego.mean(-1), frame) + .25*masked_mean(binary.mean(-1), known)
        if self.variant == 3:
            latent = 1-F.cosine_similarity(self.latent(h).float(), batch['hidden'].float(), dim=-1)
            xy, a, b, flags = self.chunk(h)
            mouse, u, v, buttons = batch['logits'].split((2, 3, 3, 7), -1)
            soft = F.smooth_l1_loss(xy, mouse, reduction='none', beta=.25).sum(-1)
            for x, target in ((a, u), (b, v)):
                soft = soft + F.kl_div(x.log_softmax(-1), target.softmax(-1), reduction='none').sum(-1)
            soft = soft + F.binary_cross_entropy_with_logits(
                flags, buttons.sigmoid(), reduction='none').mean(-1)
            distill = .3*masked_mean(soft, live) + .2*masked_mean(latent, frame)
        return torch.stack((bc, aux, distill))


def turn_weights(mouse, live, source, factor):
    """Rebalance human axes while preserving the total human tick weight."""
    human = ((source == 2) | (source == 3))[:, None, None]
    active = ((mouse.abs() >= .5) & live[..., None]).any(-2)
    weight = 1. + (factor-1.)*active.float()
    counts = live.sum(-1, keepdim=True)*human
    scale = (2*counts.sum()).clamp_min(1)/(weight*counts).sum().clamp_min(1e-8)
    return torch.where(human, weight*scale, 1.)
