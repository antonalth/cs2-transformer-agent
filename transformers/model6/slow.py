"""Model 6.2 slow policy. Map causal visual features to a route at 2 Hz."""
import time
import json

import torch
from torch import nn
import torch.nn.functional as F

from .executor_data import CADENCE, read, write
from .executor import relative, wrap

# All arms use the frozen full02 observation and hybridbias executor.
ARMS = ('frame','recent','memory','codes')
SOURCE = 'ex62_01'
K = 128
POSITION_SCALE = (88,88,30,165,165,50,225,225,65,280,280,80)


def targets(pose, steps):
    """Four position knots and just the first change in view. No keys as inputs."""
    knots = pose[:,::CADENCE]
    length = steps//CADENCE
    if steps%CADENCE or knots.size(1)<length+4:
        raise ValueError('incomplete target sequence')
    windows = knots.unfold(1,5,1)[:,:length].transpose(-1,-2)
    p = relative(windows[:,:,:1],windows[:,:,1:])
    return torch.cat((p[...,:3].flatten(-2),p[...,0,3:]),-1)


def as_path(plan):
    """Executor expects four rows of (forward, right, up, yaw, pitch)."""
    return torch.cat((plan[...,:12].unflatten(-1,(4,3)),
                      F.pad(plan[...,None,12:],(0,0,0,3))),-1)


def encode(plan):
    scale = plan.new_tensor(POSITION_SCALE)
    return torch.cat((plan[...,:12]/scale,torch.asinh(plan[...,12:]/6)/2),-1)


def decode(y):
    scale = y.new_tensor(POSITION_SCALE)
    return torch.cat((y[...,:12]*scale,torch.sinh(2*y[...,12:].clamp(-2,2))*6),-1)


def tokens(h):
    """At refresh t use h[t], h[t-1] and the mean of h[t-8:t]."""
    b,t,c = h.shape
    if t%CADENCE:
        raise ValueError('need complete segments')
    x = h.float().view(b,-1,CADENCE,c)
    last = F.pad(x[:,:-1,-1],(0,0,1,0))
    avg = F.pad(x[:,:-1].mean(-2),(0,0,1,0))
    return torch.cat((x[:,:,0],last,avg),-1)


def stream_token(current, history):
    if not history:
        return torch.cat((current,torch.zeros_like(current),torch.zeros_like(current)),-1)
    if len(history)!=CADENCE:
        raise ValueError('incomplete visual history')
    return torch.cat((current, history[-1],torch.stack(history,1).mean(1)),-1)


def centers(y):
    """Training-only trajectory vocabulary. Equal weights after target scaling."""
    flat = y.flatten(0,1)
    rng = torch.Generator(device=y.device).manual_seed(6270)
    pool = flat[torch.randperm(len(flat),generator=rng,device=y.device)[:65536]]
    c = pool[:K].clone()
    for _ in range(25):
        ids = torch.cdist(pool,c).argmin(-1)
        # One pseudo-observation keeps rare and empty clusters defined.
        count = c.new_ones(K,1).index_add_(0,ids,c.new_ones(len(ids),1))
        c = c.index_add(0,ids,pool)/count
    return c


class Slow(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.register_buffer('vocab',torch.zeros(K,14))
        self.embedding = nn.Sequential(nn.LayerNorm(512 if arm=='frame' else 1536),
                                       nn.Linear(512 if arm=='frame' else 1536,256),
                                       nn.LayerNorm(256),nn.SiLU(),nn.Dropout(.15))
        self.memory = None if arm in ('frame','recent') else nn.GRU(256,256,batch_first=True)
        self.head = nn.Sequential(nn.Linear(256,256),nn.SiLU(),
                                  nn.Linear(256,K if arm=='codes' else 14))

    def forward(self, x, state=None):
        z = self.embedding(x[...,:512] if self.arm=='frame' else x)
        if self.memory is not None:
            z,state = self.memory(z,state)
        return self.head(z),state

    def predict(self,x,state=None):
        out,state = self(x,state)
        y = self.vocab[out.argmax(-1)] if self.arm=='codes' else out
        return decode(y),state

    def loss(self, x, target, classes):
        out,_ = self(x)
        if self.arm=='codes':
            return F.cross_entropy(out.flatten(0,1),classes.flatten())
        return F.smooth_l1_loss(out,target,beta=.15)


def diagnostics(pred, target):
    delta = (pred[...,:12]-target[...,:12]).unflatten(-1,(4,3))
    err = delta[...,:2].norm(dim=-1)
    yaw = wrap(pred[...,12]-target[...,12]).abs()
    return dict(near=float(err[...,0].mean()), end=float(err[...,-1].mean()),
                xy=float(err.mean()),yaw=float(yaw.mean()),
                speed=float(pred[...,:2].norm(dim=-1).mean()*2),
                score=float((encode(pred)-encode(target)).abs().mean()))


def data(root,split):
    ds = read(root,split)
    x = tokens(ds['h'])
    y = targets(ds['pose'],ds['h'].size(1))
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError('invalid demonstrations')
    return x,y,set(n[0] for n in ds['names'])


@torch.no_grad()
def offline(net,x,y):
    net.eval()
    return diagnostics(net.predict(x)[0],y)


def train(root,args):
    torch.manual_seed(6262)
    x,y,series = data(root,'train')
    dx,dy,held = data(root,'dev')
    if series&held:
        raise ValueError('overlapping series')
    net = Slow(args.arm).cuda()
    target = encode(y)
    classes = None
    if args.arm=='codes':
        net.vocab.copy_(centers(target))
        classes = torch.cat([torch.cdist(z,net.vocab).argmin(1)
                             for z in target.flatten(0,1).split(16384)]).reshape(target.shape[:2])
    bs = 128
    epochs = 14
    steps = epochs*((len(x)+bs-1)//bs)
    opt = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.03,fused=True)
    rng = torch.Generator(device=x.device).manual_seed(6263)
    print('training',args.arm,'clips',len(x),'series',len(series),'decisions',x.shape[0]*x.shape[1])
    history = []
    step = 0
    best = None
    start = time.monotonic()
    for epoch in range(epochs):
        net.train()
        losses = []
        for ids in torch.randperm(len(x),generator=rng,device=x.device).split(bs):
            step += 1
            opt.param_groups[0]['lr'] = .001*min(1.,step/150.,.1+3*(1-step/steps))
            opt.zero_grad(set_to_none=True)
            loss = net.loss(x[ids],target[ids],classes[ids] if classes is not None else None)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            losses.append(loss.detach())
        dev = offline(net,dx,dy)
        row = dict(epoch=epoch+1,loss=float(torch.stack(losses).mean()),dev=dev)
        history.append(row)
        print(json.dumps(row,allow_nan=False))
        if best is None or dev['score']<best['score']:
            best = dict(score=dev['score'],epoch=epoch+1,
                        state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()})
    write(root/f'{args.arm}.pt',dict(**best,arm=args.arm,seed=6262,history=history,
          steps=step,frames=len(x)*x.size(1)*CADENCE,series=len(series),
          params=sum(p.numel() for p in net.parameters()),seconds=time.monotonic()-start))
    print('saved',args.arm,'epoch',best['epoch'])
