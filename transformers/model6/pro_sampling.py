"""Conditional movement logits for PPO and evaluation-only sampler comparisons."""
import torch

from .single_live import SharedNoise


SAMPLERS = ('independent', 'shared4', 'active4', 'hold4', 'move4', 'bias2', 'sticky50')


def sticky_logits(logits, previous, fresh, temperature):
    """Per axis, mix half the original policy with half the previous action.

    Add one whole partition function of mass to the previous category.
    Neutral is a category too. At life start use the policy alone.
    """
    repeat = (previous[...,None] == torch.arange(3,device=logits.device)) & ~fresh[...,None,None]
    x = logits.float()/temperature
    weighted = torch.logaddexp(x,x.logsumexp(-1,keepdim=True))*temperature
    return torch.where(repeat,weighted.to(logits.dtype),logits)


class MovementSampler:
    """Keep policy, button and camera draws paired across all interventions.

    Start a new instance per match batch. State is per player and wiped on spawn.
    PPO would need the conditional likelihood for the chosen sampler.
    """
    def __init__(self, kind, decoder):
        if kind not in SAMPLERS or decoder.hold != 'move' or not decoder.temp:
            raise ValueError('expected a stochastic movement decoder and a known sampler')
        self.kind = kind
        self.decoder = decoder
        self.shared = SharedNoise(decoder)
        self.last = None

    def draw(self, params, generator, fresh):
        if self.kind == 'independent':
            return self.decoder.draw(params, generator)
        if self.kind in ('shared4','active4'):
            self.shared.fresh = fresh
            if self.kind == 'active4' and self.last is not None:
                # Resample after a neutral choice rather than extending a pause.
                self.shared.fresh = fresh | (self.last == 0).all(-1)
            raw = self.decoder.draw(params, generator, movement_noise=self.shared.reuse)
            self.last = raw[:,0,2:4]
            return raw
        first = self.last is None
        if first:
            self.last = torch.zeros(len(fresh), 2, dtype=torch.long, device=fresh.device)
            self.left = torch.zeros_like(fresh, dtype=torch.long)
        if self.kind == 'bias2':
            # Add two log-odds after temperature, only for a non-neutral direction.
            xy,a,b,buttons = params
            prior = self.last.masked_fill(fresh[:,None], 0)
            index = torch.arange(3, device=fresh.device)
            repeat = (prior[...,None] == index) & (prior[...,None] != 0)
            bonus = repeat.to(a.dtype)*(2*self.decoder.temp)
            params = xy,a+bonus[:,0:1],b+bonus[:,1:2],buttons
        if self.kind == 'sticky50' and not first:
            xy,a,b,buttons = params
            axes = sticky_logits(torch.stack((a,b),-2),self.last[:,None],fresh[:,None],self.decoder.temp)
            params = xy,*axes.unbind(-2),buttons
        # Always draw all four ticks even when discarding the new keys.
        raw = self.decoder.draw(params, generator)
        if self.kind in ('move4','hold4'):
            keep = (self.left > 0) & ~fresh
            raw[...,2:4] = torch.where(keep[:,None,None], self.last[:,None], raw[...,2:4])
            active = (raw[:,0,2:4] != 0).any(-1)
            duration = active.long()*3 if self.kind == 'move4' else 3
            self.left = torch.where(keep, self.left-1, duration)
        self.last = raw[:,0,2:4].long()
        return raw
