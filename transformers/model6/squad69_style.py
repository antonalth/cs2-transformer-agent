"""Bounded histogram matching on realized movement. No statistics enter the actor."""
import torch
import torch.distributed as dist
import numpy as np
from pathlib import Path
from .render import Replay
from .mixed import native_labels

# Disjoint windows at 16 Hz. Firing and initial speed are available in both domains.
def windows(pose,keys,fire,live,reset,side,length):
    n,t = live.shape
    k = (t-1)//length
    # A short episode contributes a zero table. Every rank must still reduce it.
    def chunks(x):
        return x[:,:length*k].reshape(n,k,length,*x.shape[2:])
    def binof(x,edges):
        return torch.bucketize(x.contiguous(),x.new_tensor(edges))
    good = chunks(live[:,:-1] & live[:,1:] & ~reset[:,1:]).all(2)
    diff = chunks(pose.diff(dim=1))
    angle = (diff[...,3:5]+180)%360-180
    speed = diff[...,:2].norm(dim=-1)
    key = chunks(keys)
    changes = (key[:,:,1:]!=key[:,:,:-1]).any(-1)
    reversals = (changes[:,:,1:] & (key[:,:,2:]==key[:,:,:-2]).all(-1)).sum(2)
    if length==8:
        context = chunks(fire).any(-1).long()
        values = [binof(angle[...,i].abs().sum(2),[.05,.5,1,2,4,8,16,32,64]) for i in (0,1)]
        values += [binof(angle.diff(dim=2).norm(dim=-1).amax(2),[.1,.25,.5,1,2,4,8,16]),
                   ((angle[:,:,1:]*angle[:,:,:-1]).sum(-1)<-.1).sum(2)]
        size = 2
    elif length==16:
        context = 2*chunks(fire).any(-1).long()+(speed[...,0]>3).long()
        values = [binof(speed.sum(2),[2,10,25,50,100,150,200,240]),changes.sum(2),
                  binof((key[...,0]!=0).float().mean(2),[.05,.25,.5,.75,.95]),
                  reversals,((speed[:,:,1:]<1)!=(speed[:,:,:-1]<1)).sum(2)]
        size = 4
    else:
        start = chunks(pose)[:,:,0]
        cell = (start[...,:2]/1536).floor().long().clamp(-4,3)+4
        quadrant = ((start[...,3]+45).remainder(360)/90).long()
        context = (cell[...,0]*8+cell[...,1])*8 + 4*side[:,None]+quadrant
        size = 512
        offset = diff[...,:2].sum(2).norm(dim=-1)
        efficiency = offset/speed.sum(2).clamp_min(1.)
        yaw = chunks(pose)[...,3].deg2rad()
        heading = torch.atan2(yaw.sin().mean(2),yaw.cos().mean(2)).rad2deg()
        values = [binof(offset,[10,40,120,240,400,600,800]),
                  binof(efficiency,[.1,.25,.5,.75,.9,.98]),((heading+15)%360/30).long()]
    idx = torch.stack(values,2).clamp(0,15)+16*torch.arange(len(values),device=pose.device)
    idx = idx+context[...,None]*(16*len(values))
    count = torch.zeros(size*len(values)*16,device=pose.device)
    count.scatter_add_(0,idx.flatten(),good[...,None].expand_as(idx).flatten().float())
    return idx,good,count.view(size,len(values),16)


def demo_histograms(rows,rank,smoke):
    hist = {}
    selected = [r for r in rows.values() if r['map']=='de_dust2' and r['split']=='train'][rank::4]
    for row in selected[:1 if smoke else None]:
        demo = Replay(Path('/archive/scenes')/row['file'])
        if demo.sha!=row['sha']:
            raise ValueError('wrong demonstration')
        actions = native_labels(Path('/seven/native'),demo.sha,demo.tick,demo.ids)[1]
        flags = actions[:,:,0]
        axes = np.stack(((flags>>9)&3,(flags>>3)&3),-1)
        pose = demo.state[:,:90].reshape(-1,10,9)
        # Work per side, keeping boundaries even when the roster turns over.
        cuts = np.r_[True,(np.diff(demo.tick)!=4)|(np.diff(demo.round)!=0)|(demo.ids[1:]!=demo.ids[:-1]).any(1)]
        pos,keys,fire,valid,reset = [torch.as_tensor(np.ascontiguousarray(v),device='cuda').transpose(0,1)
            for v in (pose[...,:5],axes.astype('i'),(actions&1).any(-1),
                      demo.valid.all(-1)&(pose[...,7]>0),np.broadcast_to(cuts[:,None],flags.shape))]
        for length in (8,16,64):
            for side in range(2) if length==64 else (0,):
                mask = valid
                if length==64:
                    mask = valid & (torch.as_tensor(pose[...,6].T.copy(),device='cuda')==2+side)
                _,_,count = windows(pos,keys,fire,mask,reset,side*torch.ones(10,device='cuda',dtype=torch.long),length)
                hist[length] = hist.get(length,0)+count
    for v in hist.values():
        dist.all_reduce(v)
    return hist


def adjustment(trace,human,recent,scale,mode):
    x = trace.flatten(0,1)
    live = x[...,12]>0
    lengths = (8,16,64) if mode=='round' else (8,16)
    out = torch.zeros_like(x[...,0])
    coverage = []
    for length in lengths:
        idx,good,count = windows(x[...,:5],x[...,5:7],x[...,18]>0,live,x[...,17]>0,
                                x[:,0,16].long(),length)
        dist.all_reduce(count)
        key = f'{mode}_{length}'
        previous = recent.get(key,torch.zeros_like(count))
        def freq(a):
            return a/a.sum(-1,keepdim=True).clamp_min(1)
        h,p = freq(human[length]),freq(previous)
        ok = (previous.sum(-1,keepdim=True)>=128)&(human[length].sum(-1,keepdim=True)>=128)
        reward = ((h-p)/(h+p+.001))*ok
        scores = reward.flatten()[idx].mean(-1)
        out[:,length-1:good.size(1)*length:length] += scores*good*(scale*length/16/len(lengths))
        coverage.append((ok.expand_as(count).flatten()[idx[...,0]] & good).sum()/good.sum().clamp_min(1))
        recent[key] = previous*.90+count
    return out.view_as(trace[...,0]),torch.stack(coverage).mean()
