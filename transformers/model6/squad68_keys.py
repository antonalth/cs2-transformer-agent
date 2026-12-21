"""A conditional movement distribution. The last executed key is the only feedback."""
import torch
from torch import nn
import torch.nn.functional as F

from .squad65 import mean


def history(keys,valid):
    """Previous sample and run length for each movement axis. Gaps reset the history."""
    t = torch.arange(keys.size(-2),device=keys.device)[:,None]
    previous = F.pad(keys[...,:-1,:],(0,0,1,0),value=3)
    known = valid[...,None] & (keys<3)
    previous = previous.masked_fill(~F.pad(known[...,:-1,:],(0,0,1,0)),3)
    first = torch.where((previous!=keys) | ~known,t,0).cummax(-2).values
    age = F.pad((t-first+1)[...,:-1,:],(0,0,1,0))
    return previous,age.masked_fill(previous>=3,0)


class Transitions(nn.Module):
    """Adjust six fast logits for persistence, leaving all camera and button outputs alone."""
    def __init__(self):
        super().__init__()
        self.delta = nn.Sequential(nn.Linear(14,48),nn.SiLU(),nn.Linear(48,6))
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self,base,prev,age):
        values = base.unflatten(-1,(2,3))
        odds = values.log_softmax(-1).flatten(-2)
        mask = (prev[...,None]==torch.arange(3,device=prev.device)).float()
        x = torch.cat((odds,mask.flatten(-2),age.float().clamp_max(64).log1p()),-1)
        return base+self.delta(x)*(age>0).repeat_interleave(3,-1)

    def loss(self,p,action,valid):
        target = action[...,0,2:4].long()
        prev,age = history(target,valid)
        logits = self(p[...,0,2:8].detach(),prev,age)/.7
        cost = F.cross_entropy(logits.reshape(-1,3),target.clamp_max(2).flatten(),reduction='none')
        return mean(cost.view_as(target),valid[...,None] & (target<3) & (age>0))


class KeyState:
    def __init__(self,head):
        self.head,self.prev = head,None

    def apply(self,p,fresh):
        if self.prev is None:
            self.prev = torch.full((len(p),2),3,dtype=torch.long,device=p.device)
            self.age = torch.zeros_like(self.prev)
        self.prev.masked_fill_(fresh[:,None],3)
        self.age.masked_fill_(fresh[:,None],0)
        q = p.clone()
        q[:,0,2:8] = self.head(p[:,0,2:8],self.prev,self.age)
        return q

    def record(self,u):
        keys = u[:,0,2:4].long()
        self.age = 1+self.age*(self.prev==keys)
        self.prev = keys
