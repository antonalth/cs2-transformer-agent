"""Model 6.3. Continuous execution, long-range targets and conditional route scoring."""
import json
import math
import time

import torch
from torch import nn
import torch.nn.functional as F

from .executor import Executor, relative
from .executor_data import CADENCE, read, write
from .routes import Routes, future, encode, decode, select
from .slow import SOURCE, tokens
from .slow_report import load
from .teacher import Chunk

PREVIOUS = 'routes01'
EXECUTORS = ('prev','carry')
PLANNERS = ('short','long')
HORIZONS = (5,10,20)
BLOCK = 32


def objectives(pose,steps):
    """Only score future knots within this recording. No terminal padding labels."""
    origin = torch.arange(0,steps,CADENCE,device=pose.device)
    index = origin[:,None]+16*origin.new_tensor(HORIZONS)
    valid = index<pose.size(1)
    target = relative(pose[:,origin,None],pose[:,index.clamp_max(pose.size(1)-1)])
    return target[...,:2],valid


def preference(bank,next_pose,far,valid):
    """Soft ranking target. Reward a close prefix and agreement with later travel."""
    path = decode(bank.detach())[...,:2]
    near = (path-next_pose[:,:,None,:,:2]).norm(dim=-1).mean(-1)
    unit = F.normalize(path[...,-1,:],dim=-1,eps=96.)
    direction = F.normalize(far,dim=-1,eps=192.)
    dot = unit@direction.transpose(-1,-2)
    alignment = (dot*valid[...,None,:]).sum(-1)/valid.sum(-1,keepdim=True).clamp_min(1)
    return (-near/65.+2.*alignment).softmax(-1)


def preserve_ranking(original,scored):
    """Same score distribution at this state, assigned by the original BC order."""
    order = original.argsort(dim=-1,descending=True)
    return torch.empty_like(original).scatter(-1,order,scored.sort(dim=-1,descending=True).values)


class Navigator(Routes):
    def __init__(self,ranked=False):
        super().__init__('mix')
        self.ranked = ranked
        self.goals = nn.Linear(256,6)
        self.context = nn.Linear(256,64)
        self.quality = nn.Sequential(nn.Linear(84,64),nn.SiLU(),nn.Linear(64,1))

    def scores(self,h,bank):
        ctx = self.context(h).unsqueeze(-2).expand(*bank.shape[:-1],64)
        return self.quality(torch.cat((ctx,bank),-1)).squeeze(-1)

    def forward(self,x,state=None):
        logits,bank,h,state = super().forward(x,state)
        if self.ranked:
            scored = .5*logits+self.scores(h,bank)
            if self.ranked=='preserve':
                logits = preserve_ranking(logits,scored)
            elif self.ranked=='uniform':
                logits = torch.zeros_like(logits)
            else:
                logits = scored
        return logits,bank,h,state

    def objective(self,x,near,far,valid,long):
        logits,bank,h,_ = super().forward(x)
        y = encode(near)
        index = (bank.detach()-y.unsqueeze(-2)).abs().mean(-1).argmin(-1)
        ce = F.cross_entropy(logits.flatten(0,1),index.flatten())
        error = F.smooth_l1_loss(select(bank,index),y,beta=.15)
        near_loss = ce+3*error
        scale = far.new_tensor([450.,700.,1050.])[:,None]
        pred = self.goals(h).unflatten(-1,(3,2))
        cost = F.smooth_l1_loss(pred,far/scale,beta=.2,reduction='none').mean(-1)
        goal = (cost*valid).sum()/valid.expand_as(cost).sum().clamp_min(1)
        # Fit the scorer independently so its gradients cannot move the proposals.
        score = self.scores(h.detach(),bank.detach())
        target = preference(bank,near,far,valid)
        rank = -(target*score.log_softmax(-1)).sum(-1).mean()
        total = near_loss+rank+(1.25*goal if long else 0.)
        with torch.no_grad():
            def ade(values):
                p = decode(select(bank,values.argmax(-1)))
                return (p[...,:2]-near[...,:2]).norm(dim=-1).mean()
            return total,torch.stack([near_loss,goal,rank,ade(logits),ade(.5*logits+score)])


def suffixes(path,age):
    """A committed route shrinks by one knot every half second."""
    mask = torch.arange(4,device=path.device)+age[...,None]>=4
    return path.masked_fill(mask[...,None],0.)


def previous_commands(y):
    # The final tick of the *preceding* decision is the only control input.
    return F.pad(y[:,:-1,-1,2:4].long(),(0,0,1,0),value=3)


class Continuous(Executor):
    def __init__(self,kind):
        super().__init__('hybridbias')
        self.kind = kind
        if kind=='prev':
            self.prior = nn.Linear(6,512,bias=False)
            nn.init.zeros_(self.prior.weight)
        elif kind=='carry':
            self.memory = nn.GRU(512,128,batch_first=True)
            self.residual = nn.Linear(128,512,bias=False)
            nn.init.zeros_(self.residual.weight)
        else:
            raise ValueError(kind)

    def features(self,h,path,phase,previous,state=None):
        z = self.hidden(h,path,phase)
        if self.kind=='prev':
            p = (previous[...,None]==torch.arange(3,device=h.device)).float().flatten(-2)
            z = z+self.prior(p)
        else:
            memory,state = self.memory(z,state)
            z = z+self.residual(memory)
        return z,state

    def sequence(self,h,path,phase,previous,state=None):
        z,state = self.features(h,path,phase,previous,state)
        return self.output(z,path),state

    def objective(self,h,paths,y,training):
        phase = torch.arange(BLOCK,device=h.device)
        age = (phase[::CADENCE]//CADENCE)[None].expand(len(h),-1)
        prev = previous_commands(y)
        if training:
            age = torch.where(torch.rand((len(h),1),device=h.device)<.5,age,age*0)
            prev = prev.masked_fill(torch.rand_like(prev.float())<.4,3)
        p = suffixes(paths,age).repeat_interleave(CADENCE,dim=1)
        out,_ = self.sequence(h.float(),p,(phase%CADENCE).expand(len(h),-1),prev)
        ok = torch.ones_like(y[...,0],dtype=torch.bool)
        bc = Chunk.action_loss(out,y[...,:2],y.long(),ok)
        logits = torch.stack(out[1:3],-2)
        keys = y[...,2:4].long()
        # Smooth changes in probabilities only where the demonstrator held a key.
        held = (keys[:,1:,0]==keys[:,:-1,-1]) & (keys[:,1:,0]<3)
        delta = (logits[:,1:,0].softmax(-1)-logits[:,:-1,-1].softmax(-1)).square().sum(-1)
        stability = (delta*held).sum()/held.sum().clamp_min(1)
        acc = (logits.detach().argmax(-1)==keys).all(-1).float().mean()
        return bc+.6*stability,torch.stack([bc,stability,acc])


def dataset(root,split,planner):
    ds = read(root,split)
    h,pose = ds['h'],ds['pose']
    near = future(pose,h.size(1))
    if planner:
        x = torch.cat([tokens(b) for b in h.split(256)])
        far,valid = objectives(pose,h.size(1))
        data = (x,near,far,valid.expand(len(x),-1,-1))
    else:
        def blocks(v,size):
            return v.reshape(-1,size,*v.shape[2:])
        data = (blocks(h,BLOCK),blocks(near,BLOCK//CADENCE),blocks(ds['action'],BLOCK))
    return data,{n[0] for n in ds['names']}


def train(root,args):
    arm = args.arm
    planner = arm in PLANNERS
    torch.manual_seed(6319)
    net = Navigator() if planner else Continuous(arm)
    prior = root.parent/(PREVIOUS+'/mix.pt' if planner else SOURCE+'/hybridbias.pt')
    missing,extra = net.load_state_dict(load(prior)['state'],strict=False)
    if extra or not missing or any(k.split('.')[0] not in ('goals','context','quality','prior','memory','residual') for k in missing):
        raise ValueError('unexpected starting checkpoint')
    net.cuda()
    data,train_ids = dataset(root,'train',planner)
    dev,dev_ids = dataset(root,'dev',planner)
    if train_ids&dev_ids:
        raise ValueError('overlapping series')
    n = len(data[0])
    bs,epochs,lr = (48,10,.00055) if planner else (160,4,.00032)
    opt = torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.03,fused=True)
    total = epochs*math.ceil(n/bs)
    print('training',arm,n,'examples',total,'updates')
    rng = torch.Generator(device='cuda').manual_seed(6320)
    start = time.monotonic()
    history = []
    step,best = 0,None
    for epoch in range(1,epochs+1):
        net.train()
        train_loss = []
        for ids in torch.randperm(n,device='cuda',generator=rng).split(bs):
            step += 1
            opt.param_groups[0]['lr'] = lr*min(1.,step/100.,.1+3*(1-step/total))
            opt.zero_grad(set_to_none=True)
            loss,_ = net.objective(*(v[ids] for v in data),arm=='long' if planner else True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            train_loss.append(loss.detach())
        net.eval()
        with torch.no_grad():
            rows = []
            for i in range(0,len(dev[0]),bs):
                batch = [v[i:i+bs] for v in dev]
                _,metrics = net.objective(*batch,arm=='long' if planner else False)
                rows.append(metrics*len(batch[0]))
            scores = (torch.stack(rows).sum(0)/len(dev[0])).tolist()
        fields = ['bc','goal','rank','ade','ranked_ade'] if planner else ['bc','stability','accuracy']
        row = dict(epoch=epoch,elapsed=time.monotonic()-start,train=float(torch.stack(train_loss).mean()),
                   **dict(zip(fields,scores,strict=True)))
        history.append(row)
        print(json.dumps(row,allow_nan=False))
        criterion = row['bc']
        if best is None or criterion<best['loss']:
            best = dict(arm=arm,epoch=epoch,loss=criterion,state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()})
    write(root/f'{arm}.pt',dict(**best,history=history,steps=step,examples=n))
    print('saved roam_fit',arm,best['epoch'])
