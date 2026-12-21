"""Model 6.4. One slow visual memory, one fast action readout, no routing."""
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from .executor_data import CADENCE, read
from .roam import objectives
from .slow import Slow, encode, stream_token, targets, tokens
from .slow_report import load
from .teacher import Chunk

SOURCE = Path('/out/roam63a')
ARMS = ('flat','latent','aux','human')
CHANNELS = (2,3,3,7)


def cuts(fresh):
    """Invalidate a plan immediately on death. Reinitialize at the next refresh."""
    f = fresh.unflatten(1,(-1,CADENCE))
    between = f[:,:,1:].any(-1)
    reset = f[:,:,0] | F.pad(between[:,:-1],(1,0))
    invalid = F.pad(f[:,:,1:].int().cumsum(-1)>0,(1,0))
    return reset,invalid.flatten(1,2)


def split_lives(reset):
    """Index the 2 Hz tokens as contiguous per-life rows for a single GRU call."""
    start = reset.clone()
    start[:,0] = True
    b,t = torch.where(start)
    sizes = torch.diff(torch.cat((b*reset.size(1)+t,t.new_tensor([reset.numel()]))))
    j = torch.arange(sizes.max().item(),device=t.device)
    life,age = torch.where(j[None]<sizes[:,None])
    return life,age,(len(t),len(j))


def intervention(z,mode):
    if mode=='zero':
        return torch.zeros_like(z)
    if mode=='shuffle':
        if len(z)<2:
            raise ValueError('shuffle needs independent lanes')
        return z.roll(1,0)
    if mode not in ('own','recent'):
        raise ValueError(mode)
    return z


class Single(nn.Module):
    """The slow message is held for eight frames. Only action emits controls."""
    def __init__(self,arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.slow = Slow('memory')
        self.slow.embedding[-1] = nn.Identity()
        self.slow.head = nn.Sequential(nn.Linear(256,64),nn.LayerNorm(64))
        self.forecast = nn.Linear(64,20)
        self.visual = nn.Sequential(nn.LayerNorm(512),nn.Linear(512,192))
        self.spatial = nn.Sequential(nn.Linear(7,96),nn.SiLU(),nn.Linear(96,96),nn.SiLU())
        self.body = nn.Sequential(nn.Linear(192+96+64,256),nn.SiLU(),nn.Linear(256,192),nn.SiLU())
        self.action = nn.Linear(192,4*15)
        self.value = nn.Linear(192,2)
        nn.init.zeros_(self.value.weight)
        nn.init.zeros_(self.value.bias)

    def initialize(self):
        old = load(SOURCE/'long.pt')['state']
        for k,m in [('embedding',self.slow.embedding),('memory',self.slow.memory)]:
            prefix = 'policy.'+k+'.'
            m.load_state_dict({key[len(prefix):]:v for key,v in old.items() if key.startswith(prefix)})

    def plan(self,h,fresh=None,recent=False):
        x = tokens(h)
        if recent:
            if fresh is not None:
                x[:,:,512:].masked_fill_(cuts(fresh)[0][:,:,None],0)
            return self.slow(x.reshape(-1,1,x.size(-1)))[0].view(*x.shape[:2],-1)
        if fresh is None:
            return self.slow(x)[0]
        reset,_ = cuts(fresh)
        x[:,:,512:].masked_fill_(reset[:,:,None],0)
        life,age,shape = split_lives(reset)
        seq = x.new_zeros(*shape,x.size(-1))
        seq[life,age] = x.flatten(0,1)
        return self.slow(seq)[0][life,age].view(*x.shape[:2],-1)

    def execute(self,h,local,z):
        # No controller chooses, replaces, or blends any part of the output.
        if self.arm=='flat':
            z = torch.zeros_like(z)
        x = self.body(torch.cat((self.visual(h.float()),self.spatial(local),z),-1))
        return self.action(x).unflatten(-1,(4,15)),self.value(x)

    def forward(self,h,local,fresh=None,mode='own'):
        z = self.plan(h,fresh,recent=mode=='recent')
        message = intervention(z,mode).repeat_interleave(CADENCE,dim=1)
        if fresh is not None:
            message = message.masked_fill(cuts(fresh)[1][...,None],0.)
        params,value = self.execute(h,local,message)
        return params,value,self.forecast(z)


class Stream:
    """Streaming equivalent of Single.forward. History contains only earlier views."""
    def __init__(self,model,mode='own',prefix=None):
        self.model,self.mode = model,mode
        self.history = []
        self.state = self.pending = None
        if prefix is not None:
            _,self.state = model.slow(tokens(prefix))
            self.history = list(prefix[:,-CADENCE:].float().unbind(1))

    def __call__(self,h,local,fresh):
        if self.pending is None:
            self.pending = fresh.clone()
        else:
            self.pending |= fresh
        if len(self.history) in (0,CADENCE):
            x = stream_token(h.float(),self.history)
            x[:,512:].masked_fill_(self.pending[:,None],0)
            if self.state is not None:
                self.state = self.state.masked_fill(self.pending[None,:,None],0.)
            z,self.state = self.model.slow(x[:,None],None if self.mode=='recent' else self.state)
            self.message = intervention(z[:,0],self.mode)
            self.pending.zero_()
            self.history.clear()
        self.history.append(h.float().clone())
        z = self.message.masked_fill(self.pending[:,None],0)
        return self.model.execute(h,local,z)


def demo_data(split,rank=None):
    if rank is None:
        ds = read(SOURCE,split)
    else:
        shard = load(SOURCE/f'{split}{rank}.pt')
        ds = {k:shard[k].cuda() for k in ('h','pose','action')}
        ds['names'] = shard['names']
    h,pose = ds['h'],ds['pose']
    near = encode(targets(pose,h.size(1)))
    far,valid = objectives(pose,h.size(1))
    far = far/far.new_tensor([450.,700.,1050.])[:,None]
    return (h,ds['action'],near,far,valid.expand(len(h),-1,-1)),{v[0] for v in ds['names']}


def imitation(outputs,action,near,far,valid):
    params,_,pred = outputs
    mask = torch.ones_like(action[...,0],dtype=torch.bool)
    bc = Chunk.action_loss(params.split(CHANNELS,-1),action[...,:2],action.long(),mask)
    cost = F.smooth_l1_loss(pred[...,14:].unflatten(-1,(3,2)),far,beta=.2,reduction='none').mean(-1)
    goals = (cost*valid).sum()/valid.sum().clamp_min(1)
    aux = F.smooth_l1_loss(pred[...,:14],near,beta=.15)+goals
    return bc,aux


def demo_input(h):
    # The archived demo cache contains only global features. Local image
    # observations are present on all D samples and all live simulator frames.
    return h.new_zeros(*h.shape[:2],7,dtype=torch.float32)


def weights(arm):
    return (1.5 if arm=='human' else .5, .6 if arm in ('human','aux') else 0.)
