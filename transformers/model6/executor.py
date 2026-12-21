"""Model 6.2 visual executor. The only future input is a low-rate relative path."""
import json
import math
import time

import torch
from torch import nn
import torch.nn.functional as F

from .executor_data import CADENCE, FUTURE, STEPS, backbone, read, write
from .teacher import Chunk

ARMS = {
    'visual': (), 'near': (1,), 'goal': (8,), 'coarse': (2,4,8),
    'full': tuple(range(1,9)), 'plan': tuple(range(1,9)),
    'bias': tuple(range(1,9)), 'integral': tuple(range(1,9)),
    'pair': (1,2), 'two': (1,2,3,4), 'compact': (1,2,4), 'robust': (1,2,4),
    'nearbias': (1,), 'pairbias': (1,2), 'twobias': (1,2,3,4), 'flex': tuple(range(1,9)),
    'blindbias': (1,2,3,4), 'turnbias': (1,), 'route': (1,2,3,4), 'hybridbias': (1,2,3,4)
}
POINTS = FUTURE//CADENCE


def wrap(x):
    return (x+180)%360-180


def relative(origin, target):
    """Ego frame, in forward/right/up units and right/up degrees."""
    x,y,z = (target[...,:3]-origin[...,:3]).unbind(-1)
    theta = torch.deg2rad(origin[...,3])
    c,s = theta.cos(), theta.sin()
    return torch.stack((x*c+y*s, x*s-y*c, z, wrap(origin[...,3]-target[...,3]),
                        origin[...,4]-target[...,4]), -1)


def plans(pose):
    # All anchors are defined on the reference path, never on a live actor.
    # After an error, neither its position nor its view is recentered for it.
    if pose.shape[1]!=STEPS-CADENCE+FUTURE+1:
        raise ValueError('incomplete path')
    knots = pose[:,::CADENCE]
    spans = knots.unfold(1, POINTS+1, 1).transpose(-1,-2)
    return relative(spans[:,:,:1], spans[:,:,1:])


def encode(path):
    t = torch.arange(1,POINTS+1,device=path.device,dtype=path.dtype)[:,None]
    xyz = path[...,:3]/(115*t)
    angle = torch.asinh(path[...,3:]/5.)
    return torch.cat((xyz, angle),-1).clamp(-5,5)


class Executor(nn.Module):
    """One common action head. A plan is held fixed across eight visual decisions."""
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        mask = torch.tensor([i in ARMS[arm] for i in range(1,POINTS+1)])
        mask = mask[:,None]
        if arm in ('route','turnbias','hybridbias'):
            mask = mask.expand(-1,5).clone()
        if arm == 'route':
            mask[:,3:] = False
        if arm == 'turnbias':
            mask[:,:3] = False
        if arm == 'hybridbias':
            mask[1:,3:] = False
        self.register_buffer('mask',mask.float())
        self.chunk = Chunk(512)
        self.intent = nn.Sequential(nn.Linear(POINTS*5+CADENCE,192),nn.SiLU(),nn.Linear(192,512))
        self.register_buffer('clock',torch.eye(CADENCE))

    def hidden(self,h,path,phase):
        """Accept a dense 2 Hz path through this arm's horizon or the full benchmark path."""
        horizon = max(ARMS[self.arm], default=0)
        if path.shape[-1] != 5 or path.shape[-2] not in (horizon, POINTS):
            raise ValueError(f'{self.arm} expects {horizon} or {POINTS} waypoints of width 5')
        if path.shape[-2] < POINTS:
            path = F.pad(path, (0, 0, 0, POINTS-horizon))
        # Same clock information for every treatment, including the control.
        plan = torch.cat(((encode(path)*self.mask).flatten(-2),self.clock[phase]),-1)
        if self.arm in ('plan','blindbias'):
            h = torch.zeros_like(h)
        linear, activation, _ = self.chunk.net
        return activation(linear(h)+self.intent(plan))

    def forward(self,h,path,phase):
        return self.output(self.hidden(h,path,phase),path)

    def output(self,hidden,path):
        x = self.chunk.net[-1](hidden).float().unflatten(-1,(4,15))
        mouse, side, walk, flags = x.split((2,3,3,7),-1)
        if self.arm.endswith('bias'):
            # Spread the first angular target evenly. Allow a small, bounded
            # learned correction to each tick. No position or mouse labels here.
            mouse = path[...,:1,3:]/(4*CADENCE)+.5*torch.tanh(mouse/.5)
        return mouse,side,walk,flags

    def segment(self,h,path):
        n = len(h)
        return self(h,path[:,None].expand(-1,CADENCE,-1,-1),
                    torch.arange(CADENCE,device=h.device).expand(n,-1))


def dataset(shard):
    pack = lambda x:x.flatten(0,1).unflatten(0,(-1,CADENCE))
    return pack(shard['h']), plans(shard['pose']).flatten(0,1), pack(shard['action'])


def objective(net, outputs, target):
    valid = torch.ones_like(target[...,0],dtype=torch.bool)
    loss = Chunk.action_loss(outputs,target[...,:2],target.long(),valid)
    if net.arm in ('integral','compact','robust'):
        # The model must also reproduce total rotation over a full 0.5 s,
        # without fixing how it is distributed inside the window.
        diff = (outputs[0]-target[...,:2]).sum((-2,-3))
        loss = loss + .08*F.smooth_l1_loss(diff,torch.zeros_like(diff),beta=1.)
    return loss


@torch.no_grad()
def score(net, dev):
    h, path, target = dev
    rows = {}
    for name in ('correct','shuffled','suffix','zero'):
        p = path
        if name=='shuffled':
            p = path.roll(8,0)
        if name=='suffix':
            p = torch.cat((path[:,:1], path.roll(8,0)[:,1:]),1)
        if name=='zero':
            p = torch.zeros_like(path)
        out = net.segment(h.float(),p)
        y = target[...,2:4]
        ok = (y<3).all(-1)
        same = (torch.stack([x.argmax(-1) for x in out[1:3]],-1)==y).all(-1)
        d = (out[0]-target[...,:2]).sum((-2,-3))
        rows[name] = dict(movement=float(same[ok].float().mean()),
                          drift=float(d.abs().mean()),bc=float(Chunk.action_loss(
                              out,target[...,:2],target.long(),torch.ones_like(ok))))
    return rows


def train(root,args):
    torch.manual_seed(6202)
    source = backbone()
    net = Executor(args.arm).cuda()
    net.chunk.load_state_dict(source.chunk.state_dict())
    del source
    trainset = read(root,'train',smoke=args.smoke)
    dev = read(root,'dev',smoke=args.smoke)
    if {r[0] for r in trainset['names']} & {r[0] for r in dev['names']}:
        raise ValueError('overlapping series')
    h,path,target = dataset(trainset)
    dev = dataset(dev)
    opt = torch.optim.AdamW(net.parameters(),lr=.00065,weight_decay=.03,fused=True)
    by = 16 if args.smoke else 256
    epochs = 2 if args.smoke else 8
    steps = epochs*math.ceil(len(h)/by)
    generator = torch.Generator(device='cuda').manual_seed(6203)
    print('training',args.arm,'clips',len(trainset['names']),'updates',steps)
    start = time.monotonic()
    history = []
    step = 0
    for epoch in range(epochs):
        losses = []
        for ids in torch.randperm(len(h),device='cuda',generator=generator).split(by):
            step += 1
            lr = .00065*min(1.,step/min(120,steps*.1),.1+4.5*(1-step/steps))
            opt.param_groups[0]['lr'] = lr
            opt.zero_grad(set_to_none=True)
            goals = path[ids]
            if net.arm=='robust':
                # Same human labels. Approximate a slightly inaccurate planner
                # without changing the order or the validation perturbations.
                goals = goals+torch.randn_like(goals)*goals.new_tensor([6,6,2,2.5,1.5])
            if net.arm=='flex':
                # Train with different amounts of the future available.
                horizon = torch.randint(1,POINTS+1,(len(ids),1),device=h.device)
                goals = goals.masked_fill((torch.arange(POINTS,device=h.device)>=horizon)[...,None],0)
            out = net.segment(h[ids].float(),goals)
            loss = objective(net,out,target[ids])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            losses.append(loss.detach())
        row = dict(epoch=epoch+1, step=step, loss=float(torch.stack(losses).mean()),
                   dev=score(net,dev),elapsed=time.monotonic()-start)
        print(json.dumps(row,allow_nan=False))
        history.append(row)
    write(root/f'{args.arm}.pt',dict(arm=args.arm,state=net.state_dict(),steps=steps,
                                    history=history,frames=len(h)*CADENCE,epochs=epochs,
                                    params=sum(p.numel() for p in net.parameters())))
    print('saved',args.arm)
