"""Supervised route probes. All variants predict at the same 1 Hz anchors."""
import argparse
import json
import os
from pathlib import Path
import time

import torch
from torch import nn
import torch.nn.functional as F

from .executor import relative
from .rl_squad65 import Demos
from .squad65 import mean
from .squad66 import TeamMemory

TRIALS = (('solo','one_hz'), ('split','five_hz'), ('all','overlap'), ('identity','map_aux'))
HORIZONS = (.5,1,2,5,10,15)


def pool(features,mode):
    """Cover every causal frame up to the latest observation. One life per demo."""
    step = {'one_hz':[0],'five_hz':[0,4,8,11,14]}.get(mode,[0,8])
    h = features[...,:512].float()
    t = torch.arange(0,h.size(2),16,device=h.device)
    time = (t[:,None]+t.new_tensor(step)).flatten()
    left = (time-15).clamp_min(0) if mode=='overlap' else F.pad(time[:-1]+1,(1,0))
    csum = F.pad(h.cumsum(2),(0,0,1,0))
    avg = (csum[:,:,time+1]-csum[:,:,left])/(time-left+1)[:,None]
    last = h[:,:,(time-1).clamp_min(0)].clone()
    last[:,:,0] = 0.
    return torch.cat((h[:,:,time],last,avg),-1),time,len(step)


class Routes(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode = mode
        self.embed = nn.Sequential(nn.LayerNorm(1536),nn.Linear(1536,256),nn.LayerNorm(256),nn.SiLU())
        self.planner = TeamMemory()
        self.head = nn.Linear(256,len(HORIZONS)*6)
        if mode=='identity':
            self.seat = nn.Embedding(5,256)
        if mode=='map_aux':
            self.area = nn.Linear(256,len(HORIZONS)*256)

    def forward(self,x,pose):
        raw,t,rate = pool(x,self.mode)
        alive = pose[:,:,t,7]>0
        reset = (t==0).expand_as(alive)
        inp = self.embed(raw)
        if self.mode=='identity':
            # Permute the mapping during training. No persistent role per seat.
            ids = torch.arange(5,device=x.device).expand(len(x),5)
            if self.training:
                ids = torch.rand(len(x),5,device=x.device).argsort(1)
            inp = inp+self.seat(ids)[:,:,None]
        state = self.planner(inp,alive,reset,self.mode!='solo',timestamps=t/8,
                             all_heads=self.mode in ('all','identity'))[:,:,::rate]
        pred = self.head(state).unflatten(-1,(len(HORIZONS),6))
        anchors = t[::rate]
        now = pose[:,:,anchors,None]
        future = pose[:,:,anchors[:,None]+anchors.new_tensor([int(h*16) for h in HORIZONS])]
        valid = (now[...,7]>0) & (future[...,7]>0)
        rel = relative(now,future)
        def ray(yaw,pitch):
            yaw,pitch = yaw.deg2rad(),-pitch.deg2rad()
            return torch.stack((pitch.cos()*yaw.cos(),pitch.cos()*yaw.sin(),pitch.sin()),-1)
        aim = ray(rel[...,3],future[...,4])
        same = ray(torch.zeros_like(rel[...,3]),now[...,4].expand_as(rel[...,3]))
        scale = pose.new_tensor([95.,170.,280.,450.,700.,900.])[:,None]*pose.new_tensor([1.,1.,.32])
        pos = F.smooth_l1_loss(pred[...,:3],rel[...,:3]/scale,reduction='none',beta=.15)
        cosine = (F.normalize(pred[...,3:],dim=-1)*aim).sum(-1)
        loss = mean(pos.mean(-1)+1-cosine,valid)
        if self.mode=='map_aux':
            xy = ((future[...,:2]/384).floor().long()+8).clamp(0,15)
            target = xy[...,0]*16+xy[...,1]
            nll = F.cross_entropy(self.area(state).reshape(-1,256),target.flatten(),reduction='none')
            loss = loss+.12*mean(nll.view_as(valid),valid)
        if self.training:
            return loss
        def total(x):
            return (x*valid).sum((1,2))
        def degrees(x):
            return torch.acos(x.clamp(-1,1)).rad2deg()
        return torch.stack((valid.sum((1,2)),total((pred[...,:2]*scale[...,:2]-rel[...,:2]).norm(dim=-1)),
                            total(rel[...,:2].norm(dim=-1)),total(degrees(cosine)),
                            total(degrees((aim*same).sum(-1)))),1)


def fit(train,test,mode,seed,epochs):
    torch.manual_seed(seed)
    rng = torch.Generator(device='cuda').manual_seed(seed)
    net = Routes(mode).cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.0004,weight_decay=.01,fused=True)
    start = time.monotonic()
    for epoch in range(epochs):
        for idx in torch.randperm(train.n,generator=rng,device='cuda').split(8):
            loss = net(train.tensors[0][idx],train.tensors[1][idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
    net.eval()
    with torch.no_grad():
        rows = [net(*test[i:i+8][:2]) for i in range(0,test.n,8)]
        full = torch.cat(rows).double().cpu()
        n,xy,zero,angles,constant = full.sum(0)
    return dict(seed=seed,seconds=round(time.monotonic()-start,2),horizons=HORIZONS,count=n.tolist(),
                horizontal=(xy/n).tolist(),stationary=(zero/n).tolist(),angle=(angles/n).tolist(),
                fixed_angle=(constant/n).tolist(),by_clip=full.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--epochs',type=int,default=3)
    parser.add_argument('--seeds',type=int,nargs='+',default=[66,166])
    args = parser.parse_args()
    if not args.name.isidentifier() or args.epochs<1:
        parser.error('invalid run')
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    torch.set_float32_matmul_precision('high')
    train,test = (Demos(Path('/out/squad65data'),k) for k in ('train','test'))
    if train.series & test.series:
        raise ValueError('series overlap')
    root = Path('/out')/args.name
    for mode in TRIALS[rank]:
        rows = []
        for seed in args.seeds:
            row = fit(train,test,mode,seed,args.epochs)
            print(mode,seed,row['seconds'],row['horizontal'],row['angle'],flush=True)
            rows.append(row)
        (root/f'route_{mode}.json').write_text(json.dumps(dict(epochs=args.epochs,rows=rows,
                                  series=[r[0] for r in test.meta]),allow_nan=False))


if __name__=='__main__':
    main()
