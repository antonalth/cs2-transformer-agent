"""One visual executor with explicit short waypoints and a shared team route choice."""
import torch
from torch import nn
import torch.nn.functional as F

from .executor import relative
from .single import CHANNELS
from .squad65 import mean
from .squad66 import Joint, STRIDE
from .teacher import Chunk

MODES = 3
HORIZONS = (8,16,24,32,80,160,240)
FUTURE = max(HORIZONS)


class TeamPolicy(Joint):
    plan_width = 128+24+6

    def __init__(self,source=None):
        super().__init__('joint')
        if source is not None:
            self.load_state_dict(source)
        self.arm = 'team67'
        self.near = nn.Linear(128,24)
        with torch.no_grad():
            # Transfer 6.6 forecasts at 0.5, 1, 1.5 and 2 s.
            for new,old in zip(self.near.parameters(),self.forecast.parameters()):
                new.copy_(old[:48].unflatten(0,(8,6))[1::2].flatten(0,1))
        del self.forecast
        self.routes = nn.Linear(128,MODES*6)
        self.choose = nn.Linear(128,MODES)
        self.guide = nn.Linear(30,64,bias=False)
        nn.init.zeros_(self.guide.weight)
        nn.init.zeros_(self.value.weight)
        nn.init.zeros_(self.value.bias)

    def candidates(self,h,alive):
        # One categorical distribution for the team, each option contains five paths.
        pooled = (h*alive[...,None]).sum(1)/alive.sum(1).clamp_min(1)[...,None]
        return self.choose(pooled),self.routes(h).unflatten(-1,(MODES,3,2))

    def plan_group(self,raw,alive,reset,comm,cache=None,offset=0):
        h = super().plan_group(raw,alive,reset,comm,cache,offset)
        near = self.near(h).unflatten(-1,(4,6))
        near = torch.cat((near[...,:3],F.normalize(near[...,3:],dim=-1,eps=1e-4)),-1)
        logits,paths = self.candidates(h,alive)
        # In training and play the actor always follows its own predicted mode.
        idx = logits.argmax(-1)[:,None,:,None,None,None].expand(-1,h.size(1),-1,1,3,2)
        route = paths.gather(3,idx).squeeze(3)
        return torch.cat((h,near.flatten(-2),route.flatten(-2)),-1).masked_fill(~alive[...,None],0.)

    def act(self,feats,z,age):
        cond = z[...,:64]+self.adapter(torch.cat((z[...,64:128],age),-1))+self.guide(z[...,128:])
        x = self.body(torch.cat((self.visual(feats[...,:512].float()),
                                 self.spatial(feats[...,512:].float()),cond),-1))
        return self.action(x).unflatten(-1,(4,15)),self.value(x)


def targets(pose,steps):
    t = torch.arange(steps,device=pose.device)*STRIDE
    start = pose[:,:,t,None]
    after = pose[:,:,t[:,None]+t.new_tensor(HORIZONS)]
    valid = (start[...,7]>0) & (after[...,7]>0)
    # Index generation has already split at respawns and round/roster discontinuities.
    rel = relative(start,after)
    yaw,pitch = rel[...,:4,3].deg2rad(),-after[...,:4,4].deg2rad()
    look = torch.stack((pitch.cos()*yaw.cos(),pitch.cos()*yaw.sin(),pitch.sin()),-1)
    scale = pose.new_tensor([95.,170.,235.,280.])[:,None]*pose.new_tensor([1.,1.,.32])
    near = rel[...,:4,:3]/scale
    far = rel[...,4:,:2]/pose.new_tensor([450.,700.,900.])[:,None]
    return near,look,far,valid


def team_cost(logits,paths,goal,valid):
    # Choose the best complete team continuation only for *labels*. The policy may
    # never see the winner, future displacement, target positions or future mask.
    cost = F.smooth_l1_loss(paths,goal.unsqueeze(3).expand_as(paths),beta=.25,reduction='none').mean(-1)
    count = valid.sum((1,3))
    cost = (cost*valid.unsqueeze(3)).sum((1,4))/count.clamp_min(1)[...,None]
    winner = cost.detach().argmin(-1)
    select = F.cross_entropy(logits.flatten(0,1),winner.flatten(),reduction='none').view_as(count)
    reg = cost.gather(-1,winner[...,None]).squeeze(-1)
    return mean(reg,count>0),mean(select,count>0),mean((logits.argmax(-1)==winner).float(),count>0)


def imitation(net,batch,teacher=None,retention=.35,*,return_policy=False):
    feats,pose,action,valid,live = batch
    p,v,z = net(feats,live)
    ticks = valid[...,None].expand_as(action[...,0])
    bc = Chunk.action_loss(p.split(CHANNELS,-1),action[...,:2],action.long(),ticks)
    xyz,look,goal,ok = targets(pose,z.size(2))
    ok &= live[:,:,::STRIDE,None]
    knots = z[...,128:152].unflatten(-1,(4,6))
    pos = mean(F.smooth_l1_loss(knots[...,:3],xyz,beta=.15,reduction='none').mean(-1),ok[...,:4])
    view = mean(1-(knots[...,3:]*look).sum(-1),ok[...,:4])
    logits,paths = net.candidates(z[...,:128],live[:,:,::STRIDE])
    far,select,acc = team_cost(logits,paths,goal,ok[...,4:])
    anchor = bc.new_zeros(())
    if teacher is not None:
        from .rl_single_fit import distill
        with torch.no_grad():
            x = feats.flatten(0,1)
            ref = teacher(x[...,:512],x[...,512:].float())[0].view_as(p)
        anchor = distill(p[valid][None],ref[valid][None])
    loss = bc+.35*(pos+view)+.20*far+.04*select+retention*anchor+0.*v.mean()
    with torch.no_grad():
        guess = torch.stack([x[...,0,:].argmax(-1) for x in p.split(CHANNELS,-1)[1:3]],-1)
        target = action[...,0,2:4]
        move = mean((guess==target).all(-1).float(),valid & (target<3).all(-1))
        error = ((z[...,152:].unflatten(-1,(3,2))-goal).norm(dim=-1)*goal.new_tensor([450.,700.,900.]))
        stats = torch.stack((loss,bc,pos,view,far,select,anchor,move,acc,
                             mean(error[...,2],ok[...,6]),valid.sum())).detach()
    return (loss,stats,p,z) if return_policy else (loss,stats)


METRICS = ('loss','bc','position','view','route','selection','anchor','movement','mode_accuracy',
           'predicted_15s_error','frames')
