"""Supervised 2 Hz distribution over complete human trajectories, with a shared live GRU."""
import json
import time
import torch
from torch import nn
import torch.nn.functional as F

from .executor_data import CADENCE, read, write
from .executor import relative, wrap
from .slow import Slow, tokens, POSITION_SCALE

FAMILIES = {'mean':1, 'bins':128, 'mix':8, 'fine':128}
EPOCHS = (2,8,16,32)


def future(pose, steps):
    """The four relative 3D poses and camera offsets share the same origin."""
    windows = pose[:,::CADENCE].unfold(1,5,1)[:,:steps//CADENCE].transpose(-1,-2)
    if windows.size(1)*CADENCE!=steps:
        raise ValueError('incomplete supervision')
    return relative(windows[:,:,:1],windows[:,:,1:])


def encode(p):
    xyz = p[...,:3]/p.new_tensor(POSITION_SCALE).view(4,3)
    angle = torch.asinh(p[...,3:]/6.)/2.
    return torch.cat((xyz,angle),-1).flatten(-2)


def decode(y):
    u = y.unflatten(-1,(4,5))
    xyz = u[...,:3]*u.new_tensor(POSITION_SCALE).view(4,3)
    angle = 6*torch.sinh(2*u[...,3:].clamp(-2,2))
    return torch.cat((xyz,angle),-1)


def continuation(p, step):
    """Shift a committed path in its predicted ego frame. No simulator pose feedback."""
    if step==0:
        return p
    if not 0<step<4:
        raise ValueError('commitment exceeds available plan')
    signed = p*p.new_tensor([1,-1,1,-1,-1])
    local = relative(signed[...,step-1:step,:],signed[...,step:,:])
    # No new plan forecast during commitment. Mask unavailable future slots.
    return F.pad(local,(0,0,0,step))


def overlap_cost(previous,bank,period):
    """Cost of departing from the unused suffix, in the predicted local frame."""
    if not 0<period<4:
        raise ValueError('no overlapping predicted poses')
    expected = continuation(previous,period)[:,None,:4-period]
    proposed = decode(bank)[:,:,:4-period]
    gap = (expected[...,:2]-proposed[...,:2]).norm(dim=-1)/100.
    yaw = wrap(expected[...,3]-proposed[...,3]).abs()/45.
    return (gap+yaw).mean(-1).clamp_max(2.5)


def codebook(y,k):
    pool = y.flatten(0,1)
    g = torch.Generator(device=y.device).manual_seed(6270)
    pool = pool[torch.randperm(len(pool),generator=g,device=y.device)[:65536]]
    c = pool[:k].clone()
    for _ in range(25):
        ids = torch.cdist(pool,c).argmin(1)
        n = c.new_ones(k,1).index_add_(0,ids,c.new_ones(len(ids),1))
        c = c.index_add(0,ids,pool)/n
    return c


def choose(logits,temperature,rng):
    if temperature==0:
        return logits.argmax(-1)
    if temperature<0:
        raise ValueError('negative temperature')
    # Gumbel-max gives an exact categorical draw with a separate random stream.
    return (logits/temperature-torch.empty_like(logits).exponential_(generator=rng).log()).argmax(-1)


def select(bank, index):
    return bank.gather(-2,index[...,None,None].expand(*index.shape,1,bank.size(-1))).squeeze(-2)


class Routes(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm = arm
        self.k = FAMILIES[arm]
        self.policy = Slow('memory')
        self.policy.head = nn.Identity()
        self.rank = nn.Linear(256,self.k) if self.k>1 else None
        self.delta = None if arm=='bins' else nn.Linear(256,20*self.k)
        if self.delta is not None and arm!='mean':
            nn.init.zeros_(self.delta.weight)
            nn.init.zeros_(self.delta.bias)
        self.register_buffer('templates',torch.zeros(self.k,20))

    def forward(self,x,state=None):
        h,state = self.policy(x,state)
        logits = self.rank(h) if self.rank is not None else h.new_zeros(*h.shape[:-1],1)
        bank = self.templates.expand(*logits.shape,20)
        if self.delta is not None:
            bank = bank+self.delta(h).unflatten(-1,(self.k,20))
        return logits,bank,h,state

    def loss(self,x,y,labels):
        logits,bank,_,_ = self(x)
        if self.arm=='mean':
            return F.smooth_l1_loss(bank.squeeze(-2),y,beta=.15)
        if self.arm=='mix':
            # Best-of-eight supervision lets a component move with the scene.
            labels = (bank.detach()-y[...,None,:]).abs().mean(-1).argmin(-1)
        ce = F.cross_entropy(logits.flatten(0,1),labels.flatten())
        if self.arm=='bins':
            return ce
        return ce+3*F.smooth_l1_loss(select(bank,labels),y,beta=.15)


def dataset(root,split):
    ds = read(root,split)
    x = tokens(ds['h'])
    y = encode(future(ds['pose'],ds['h'].size(1)))
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError('invalid route data')
    return x,y,{n[0] for n in ds['names']}


@torch.no_grad()
def score(net,x,y):
    net.eval()
    rng = torch.Generator(device=x.device).manual_seed(6741)
    logits,bank,_,_ = net(x)
    ideal = decode(y)
    result = {}
    for temp,label in [(0,'mode'),(.85,'draw')]:
        pred = decode(select(bank,choose(logits,temp,rng)))
        dist = (pred[...,:2]-ideal[...,:2]).norm(dim=-1)
        yaw = wrap(pred[...,0,3]-ideal[...,0,3]).abs().mean()
        result[label] = dict(ade=float(dist.mean()),near=float(dist[...,0].mean()),yaw=float(yaw),
                 turn=float(pred[...,0,3:].norm(dim=-1).mean()*2))
    result['loss'] = float(net.loss(x,y,torch.cdist(y.flatten(0,1),net.templates).argmin(-1).view(y.shape[:2])))
    return result


def train(root,args):
    torch.manual_seed(6301)
    x,y,series = dataset(root,'train')
    dx,dy,dev = dataset(root,'dev')
    if series&dev:
        raise ValueError('training and validation overlap')
    net = Routes(args.arm).cuda()
    if net.k>1:
        net.templates.copy_(codebook(y,net.k))
    labels = torch.cat([torch.cdist(z,net.templates).argmin(1)
                        for z in y.flatten(0,1).split(16384)]).reshape(y.shape[:2])
    bs = 48
    epochs = EPOCHS[-1]
    steps = epochs*((len(x)+bs-1)//bs)
    opt = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.03,fused=True)
    rng = torch.Generator(device='cuda').manual_seed(6302)
    print('training',args.arm,'clips',len(x),'series',len(series),'decisions',len(x)*x.size(1))
    start = time.monotonic()
    history = []
    step = 0
    best = None
    for epoch in range(1,epochs+1):
        net.train()
        losses = []
        for ids in torch.randperm(len(x),generator=rng,device=x.device).split(bs):
            step += 1
            opt.param_groups[0]['lr'] = .001*min(1.,step/100.,.1+3*(1-step/steps))
            opt.zero_grad(set_to_none=True)
            loss = net.loss(x[ids],y[ids],labels[ids])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            losses.append(loss.detach())
        stats = score(net,dx,dy)
        row = dict(epoch=epoch,train=float(torch.stack(losses).mean()),**stats)
        history.append(row)
        print(json.dumps(row,allow_nan=False))
        record = dict(arm=args.arm,state=net.state_dict(),epoch=epoch,frames=len(x)*x.size(1)*CADENCE)
        if epoch in EPOCHS:
            write(root/f'{args.arm}_{epoch}.pt',record)
        if best is None or stats['loss']<best['loss']:
            best = dict(**record,loss=stats['loss'])
            best['state'] = {k:v.cpu().clone() for k,v in net.state_dict().items()}
    write(root/f'{args.arm}.pt',dict(**best,history=history,steps=step,seconds=time.monotonic()-start))
    print('saved',args.arm,'epoch',best['epoch'])
