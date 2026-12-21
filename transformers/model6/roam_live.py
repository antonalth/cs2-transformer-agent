"""Shared online inference for empty-map trials and the solo deathmatch controller."""
from dataclasses import dataclass,replace

import torch

from .roam import Continuous, Navigator, PREVIOUS
from .route_eval import restore
from .slow import SOURCE
from .slow_eval import head
from .slow_report import load


@dataclass(frozen=True)
class Trial:
    plan: str = 'mix'
    executor: str = 'hybridbias'
    period: int = 2  # units of half a second
    temp: float = .85
    filter: str = ''
    base: str = 'D'
    prefix: int = 44
    join: float = 0.
    stay: float = 0.


CARRY = Trial(executor='carry')
LONG = replace(CARRY,plan='long')
RANK = replace(CARRY,plan='rank')
DM_TRIALS = {
    'prev':Trial(executor='prev'),
    'carry':CARRY,
    'short':replace(CARRY,plan='short'),
    'long':LONG,
    'rank':RANK,
    'rank2':replace(RANK,period=4),
    'rankHold':replace(RANK,filter='confirm'),
    'rankDwell':replace(RANK,filter='dwell'),
    'rankSoft':replace(RANK,filter='soft'),
    'carrySoft':replace(CARRY,filter='soft'),
    'longHot':replace(LONG,temp=1.7),
    'preserve':replace(LONG,plan='preserve'),
    'uniform':replace(LONG,plan='uniform'),
    'shortRank':replace(LONG,plan='shortRank'),
    'sticky':replace(RANK,stay=.75),
    'join':replace(RANK,join=1.),
    'both':replace(RANK,stay=.75,join=1.),
    'bothSoft':replace(RANK,stay=.75,join=1.,filter='soft'),
    **{b+label:Trial(plan='',filter=kind,base=b) for b in ('B','D')
       for label,kind in [('confirm','confirm'),('dwell','dwell'),('Soft','soft')]},
}
EMPTY = {
    **{k:v for k,v in DM_TRIALS.items() if not v.stay},
    'joinSoft':replace(RANK,join=1.,filter='soft'),
    'joinLight':replace(RANK,join=.4),
    'joinStrong':replace(RANK,join=2.),
    'B':Trial(plan='',base='B'),
    'D':Trial(plan=''),
    'visual':Trial(plan='visual',executor='visual'),
    'oracle':Trial(plan='oracle'),
    'oracleCarry':replace(CARRY,plan='oracle'),
    'oraclePrev':Trial(plan='oracle',executor='prev'),
    'mean':Trial(plan='mean',temp=0.,period=4),
    'mix':Trial(),
    'mixMode':Trial(temp=0.,period=4),
    'rankMode':replace(RANK,temp=0.),
    'rankCold':replace(RANK,prefix=0),
    'rankRecent':replace(RANK,prefix=4),
    'mixHold':Trial(filter='confirm'),
    'mixDwell':Trial(filter='dwell'),
    'long2':replace(LONG,period=4),
    'carry2':replace(CARRY,period=4),
}
GROUPS = {
    'control':('B','D','visual','oracle','mean','mix','mixMode'),
    'boundary':('oraclePrev','oracleCarry','prev','carry','carry2','mixHold','mixDwell'),
    'horizon':('short','long','long2','rank','rank2','rankMode','rankRecent'),
    'filter':('Bconfirm','Bdwell','Dconfirm','Ddwell','rankCold','rankHold','rankDwell'),
    **{f'soft{i}':(case,) for i,case in enumerate(('BSoft','DSoft','carrySoft','rankSoft'))},
    **{f'choice{i}':(case,) for i,case in enumerate(('longHot','preserve','uniform','shortRank'))},
    **{f'join{i}':(case,) for i,case in enumerate(('join','joinSoft','joinLight','joinStrong'))}
}


def planner(root,kind):
    if kind in ('mix','mean'):
        return restore(root.parent/PREVIOUS,kind)
    arm = {'rank':'long','preserve':'long','uniform':'long','shortRank':'short'}.get(kind,kind)
    ck = load(root/f'{arm}.pt')
    if ck['arm']!=arm:
        raise ValueError('incorrect planner')
    net = Navigator(ranked=kind if arm!=kind else False)
    net.load_state_dict(ck['state'])
    return net.cuda().eval().requires_grad_(False)


class Movement:
    """Optional causal filters. Only the two movement axes are changed."""
    def __init__(self,kind,seed=0):
        if kind not in ('','confirm','dwell','soft'):
            raise ValueError(kind)
        self.kind = kind
        self.seed = seed
        self.last = self.pending = self.blocked = None

    def __call__(self,u,fresh):
        if not self.kind:
            return u
        request = u[:,0,2:4]
        if self.last is None:
            self.last = self.pending = request.clone()
            self.blocked = torch.zeros_like(request,dtype=torch.bool)
            if self.kind=='soft':
                self.rng = torch.Generator(device=u.device).manual_seed(self.seed+63719)
        # A proposed direction must persist for two decisions (confirm), or
        # an accepted change is held for at least two decisions (dwell).
        allow = request==self.pending if self.kind=='confirm' else ~self.blocked
        if self.kind=='soft':
            # Keep some brief movements. Use an independent draw per decision
            # and lane, without perturbing the fast or slow sampling streams.
            allow = allow | (torch.rand(len(u),1,device=u.device,generator=self.rng)<1/3)
        now = torch.where(fresh[:,None]|allow,request,self.last)
        self.blocked = (now!=self.last)&~fresh[:,None]
        self.pending,self.last = request.clone(),now
        action = u.clone()
        action[...,2:4] = now[:,None]
        return action


class Execution:
    def __init__(self,root,kind):
        self.continuous = kind in ('prev','carry')
        if self.continuous:
            ck = load(root/f'{kind}.pt')
            if ck['arm']!=kind:
                raise ValueError('incorrect executor')
            self.net = Continuous(kind).cuda()
            self.net.load_state_dict(ck['state'])
            self.net.eval().requires_grad_(False)
        else:
            self.net = head(root.parent/SOURCE,kind)
        self.reset()

    def reset(self):
        self.state = self.previous = None

    def observe(self,action):
        self.previous = action[:,-1,2:4].long()

    def __call__(self,h,plan,phase,fresh):
        if not self.continuous:
            return self.net(h,plan,phase)
        if self.previous is None:
            self.previous = torch.full((len(h),2),3,device=h.device,dtype=torch.long)
        self.previous.masked_fill_(fresh[:,None],3)
        if self.state is not None:
            self.state.masked_fill_(fresh[None,:,None],0)
        hidden,self.state = self.net.features(h[:,None],plan[:,None],phase[:,None],
                                              self.previous[:,None],self.state)
        self.features = hidden[:,0]
        out = self.net.output(hidden,plan[:,None])
        return tuple(v[:,0] for v in out)


class Filtered:
    """Feed the actual dispatched command back into both recurrent policies."""
    def __init__(self,steer,base,trial,seed):
        self.steer,self.base = steer,base
        self.filter = Movement(trial.filter,seed)

    def __call__(self,controls,generator,fresh,confidence):
        action = self.filter(self.steer(controls,generator,fresh,confidence),fresh)
        self.base.previous = action
        if self.steer is not self.base:
            self.steer.fast.observe(action)
        return action
