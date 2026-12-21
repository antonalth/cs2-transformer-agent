"""Train the 2 Hz message and fast head together on demonstrated controls."""
import json
import time
import torch
from torch import nn
import torch.nn.functional as F

from .executor_data import CADENCE, read, write
from .executor import Executor
from .teacher import Chunk
from .slow import SOURCE, Slow, encode, targets, tokens


JOINT = ('latent','aux','joint','both','plain','local','strong','turn')


class Joint(nn.Module):
    """Same modules and same initial fast head, different paths for the message."""
    def __init__(self, arm):
        super().__init__()
        if arm not in JOINT:
            raise ValueError(arm)
        self.arm = arm
        self.slow = Slow('memory')
        self.slow.head = nn.Sequential(nn.Linear(256,64),nn.LayerNorm(64))
        self.probe = nn.Linear(64,14)
        self.fast = Executor('visual')
        self.project = nn.Linear(78,512,bias=False)
        if arm=='local':
            self.slow.memory = None

    def forward(self,x,state=None):
        z,state = self.slow(x,state)
        return torch.cat((z,self.probe(z)),-1),state

    def message(self,z,route):
        # Keep identical tensor widths and explicitly cut disabled channels.
        if self.arm in ('plain','joint'):
            z = torch.zeros_like(z)
        if self.arm=='turn':
            route = F.pad(route[...,12:],(12,0))
        elif self.arm not in ('both','joint'):
            route = torch.zeros_like(route)
        return torch.cat((z,route),-1)

    def predict(self,x,state=None):
        msg,state = self(x,state)
        return self.message(*msg.split((64,14),-1)),state

    def execute(self,h,msg,phase):
        # Aggregate the slow contribution with current vision and the same
        # clock as the visual baseline. No analytic camera controller here.
        clock = self.fast.clock[phase]
        phase_embedding = self.fast.intent(F.pad(clock,(40,0)))
        linear,activation,head = self.fast.chunk.net
        y = head(activation(linear(h)+phase_embedding+self.project(msg)))
        out = y.float().unflatten(-1,(4,15)).split((2,3,3,7),-1)
        if self.arm=='turn':
            mean = 6*torch.sinh(2*msg[...,None,-2:].clamp(-2,2))/(CADENCE*4)
            return (mean+.5*torch.tanh(out[0]/.5),*out[1:])
        return out

    def objective(self,x,h,a,y):
        packet,_ = self(x)
        z,route = packet.split((64,14),-1)
        msg = self.message(z,route)
        clock = torch.arange(CADENCE,device=x.device)
        out = self.execute(h.float().unflatten(1,(-1,CADENCE)),msg[:,:,None],clock)
        labels = a.unflatten(1,(-1,CADENCE))
        valid = torch.ones_like(labels[...,0],dtype=torch.bool)
        bc = Chunk.action_loss(out,labels[...,:2],labels.long(),valid)
        aux = F.smooth_l1_loss(route,y,beta=.15)
        weight = 0 if self.arm in ('latent','plain') else (4 if self.arm=='strong' else 1)
        return (bc if not weight else bc+weight*aux),bc.detach(),aux.detach()


def dataset(root,split):
    ds = read(root,split)
    h = ds['h']
    return (tokens(h),h,ds['action'],encode(targets(ds['pose'],h.size(1)))),set(n[0] for n in ds['names'])


@torch.no_grad()
def score(net,ds):
    net.eval()
    rows = []
    for batch in zip(*(v.split(32) for v in ds)):
        rows.append(torch.stack(net.objective(*batch)))
    return torch.stack(rows).mean(0).tolist()


def train(root,args):
    torch.manual_seed(6262)
    ds,series = dataset(root,'train')
    dev,held = dataset(root,'dev')
    if series&held:
        raise ValueError('overlapping series')
    net = Joint(args.arm).cuda()
    source = torch.load(root.parent/SOURCE/'visual.pt',weights_only=True,map_location='cpu')
    net.fast.load_state_dict(source['state'])
    opt = torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.03,fused=True)
    bs,epochs = 64,8
    n = len(ds[0])
    steps = epochs*((n+bs-1)//bs)
    rng = torch.Generator(device='cuda').manual_seed(6263)
    print('training',args.arm,'clips',n,'series',len(series),'steps',steps)
    history = []
    step = 0
    best = None
    start = time.monotonic()
    for epoch in range(epochs):
        net.train()
        losses = []
        for ids in torch.randperm(n,generator=rng,device='cuda').split(bs):
            step += 1
            opt.param_groups[0]['lr'] = .0005*min(1.,step/150.,.1+3*(1-step/steps))
            opt.zero_grad(set_to_none=True)
            loss,bc,aux = net.objective(*(v[ids] for v in ds))
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            losses.append(torch.stack((bc,aux)))
        _,dev_bc,dev_aux = score(net,dev)
        avg = torch.stack(losses).mean(0).tolist()
        row = dict(epoch=epoch+1,bc=avg[0],dev_bc=dev_bc,
                   dev_aux=None if args.arm in ('latent','plain') else dev_aux)
        history.append(row)
        print(json.dumps(row,allow_nan=False))
        if best is None or dev_bc<best['score']:
            best = dict(score=dev_bc,epoch=epoch+1,
                        state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()})
    write(root/f'{args.arm}.pt',dict(**best,arm=args.arm,seed=6262,history=history,
          steps=step,frames=n*ds[1].size(1),series=len(series),
          params=sum(p.numel() for p in net.parameters()),seconds=time.monotonic()-start))
    print('saved',args.arm,'epoch',best['epoch'])
