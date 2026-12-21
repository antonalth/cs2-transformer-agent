"""One executor. Optional slow movement bias learned from whole half-second intervals."""
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from .squad65 import mean
from .squad67 import TeamPolicy
from .squad68_keys import Transitions


@dataclass(frozen=True)
class Recipe:
    retain: float = .35
    replay: float = 0.
    start: str = 'joint'
    lock: bool = False
    intent: bool = False
    future: float = 0.
    keys: bool = False
    protect_local: bool = False
    target: str = 'full'
    link: str = 'all'
    onset: bool = False


ARMS = {
    'weak':Recipe(),
    'strong':Recipe(retain=3.),
    'replay':Recipe(replay=1.),
    'both':Recipe(retain=3.,replay=1.),
    'frozen':Recipe(lock=True,replay=1.),
    'rescue':Recipe(start='final',replay=2.),
    'intent':Recipe(intent=True,replay=1.),
    'integral':Recipe(future=.20,replay=1.),
    'duration':Recipe(lock=True,replay=1.,keys=True),
    'commit':Recipe(lock=True,replay=1.,keys=True,intent=True),
    'bridge':Recipe(start='bridge',lock=True,replay=1.,keys=True,intent=True),
    'adapt':Recipe(replay=1.,keys=True,intent=True),
    'local':Recipe(replay=1.,keys=True,intent=True,protect_local=True),
    'half':Recipe(retain=1.,replay=1.,keys=True,intent=True),
    'camera':Recipe(replay=2.,keys=True,intent=True,target='camera'),
    'repair':Recipe(start='final',replay=2.,keys=True,intent=True,target='camera'),
    'flat':Recipe(start='bridge',lock=True,replay=1.,keys=True,link='none'),
    'latent':Recipe(start='bridge',lock=True,replay=1.,keys=True,link='latent'),
    'geometry':Recipe(start='bridge',lock=True,replay=1.,keys=True,link='geometry'),
    'onset':Recipe(onset=True),
}


class Hybrid(TeamPolicy):
    def __init__(self,recipe):
        super().__init__()
        self.recipe = recipe
        if recipe.intent:
            self.move_prior = nn.Linear(128,6)
            nn.init.zeros_(self.move_prior.weight)
            nn.init.zeros_(self.move_prior.bias)
        if recipe.keys:
            self.transitions = Transitions()
        if recipe.link=='geometry':
            self.waypoints = nn.Sequential(nn.Linear(30,128),nn.SiLU(),nn.Linear(128,128),nn.LayerNorm(128))

    def act(self,feats,z,age):
        if self.recipe.link=='none':
            z,age = torch.zeros_like(z),torch.zeros_like(age)
        elif self.recipe.link=='latent':
            z = torch.cat((z[...,:128],torch.zeros_like(z[...,128:])),dim=-1)
        elif self.recipe.link=='geometry':
            # Do not let the action loss hide a second message in the coordinates.
            goals = z[...,128:].detach()
            z = torch.cat((self.waypoints(goals)*(age>0),goals),dim=-1)
        p,v = super().act(feats,z,age)
        if self.recipe.intent:
            bias = self.move_prior(z[...,:128])*(age>0)
            p = torch.cat((p[...,:2],p[...,2:8]+bias.unsqueeze(-2),p[...,8:]),-1)
        return p,v


def interval_loss(p,z,action,valid,net):
    # A plan at t can influence the next eight decisions only, never t itself.
    def blocks(v):
        return F.pad(v[:,:,1:],(0,0,0,1)).unflatten(2,(-1,8))
    mask = blocks(valid[...,None]).squeeze(-1)
    loss = p.new_zeros(())
    if net.recipe.intent:
        keys = blocks(action[...,0,2:4].long())
        logits = net.move_prior(z[...,:128]).unflatten(-1,(2,3))
        target = F.one_hot(keys.clamp_max(2),3).float()
        ce = -(logits.log_softmax(-1).unsqueeze(-3)*target).sum(-1)
        loss = loss+.4*mean(ce,mask[...,None] & (keys<3))
    if net.recipe.future:
        pred = blocks(p[...,:2].sum(-2))
        ref = blocks(action[...,:2].sum(-2))
        delta = (pred-ref).cumsum(-2)
        err = F.smooth_l1_loss(delta/4,torch.zeros_like(delta),beta=.3,reduction='none').sum(-1)
        loss = loss+net.recipe.future*mean(err,mask.int().cumprod(-1).bool())
    if net.recipe.onset:
        target = action[...,:2].sum(-2)
        norm = target.norm(dim=-1)
        begin = (norm[:,:,1:]>1.) & (norm[:,:,:-1]<.25) & valid[:,:,1:] & valid[:,:,:-1]
        err = F.smooth_l1_loss(p[:,:,1:,:,:2].sum(-2),target[:,:,1:],beta=.5,reduction='none')
        loss = loss+.25*mean(err.sum(-1),begin)
    return loss
