"""Paired, fixed-camera counterfactuals using only held-out demonstration series."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from .rl_squad65 import Demos
from .rl_squad66 import ARMS, policy
from .single import CHANNELS
from .squad66 import STRIDE


def donor_rows(meta,live):
    """Match slot, side, and time alive. One donor per entire video, never a future frame."""
    series = np.array([a[0] for a in meta])
    side = np.array([a[-1] for a in meta])
    eligible = (side[:,None]==side[None,:]) & (series[:,None]!=series[None,:])
    duration = live.sum(-1).cpu().numpy()
    if (live[...,1:] & ~live[...,:-1]).any():
        raise ValueError('demo probe expects single-life clips')
    extra = duration[None,:,:]-duration[:,None,:]
    valid = eligible[:,:,None] & (extra>=0)
    if not valid.any(1).all():
        raise ValueError('cannot replace the entire live history')
    # Random but reproducible ordering for ties, avoiding repeated first-clip donors.
    cost = extra+np.random.default_rng(66).random(extra.shape)
    idx = np.where(valid,cost,np.inf).argmin(1)
    return torch.as_tensor(idx,device=live.device)


def readout(p,ref):
    _,a,b,_ = p[...,0,:].split(CHANNELS,-1)
    log = torch.stack((a,b),-2).log_softmax(-1)
    nll = -log.gather(-1,ref.clamp(0,2).long()[...,None]).squeeze(-1).sum(-1)
    return log.argmax(-1),nll


def stats(net,base,out,pose,ref,valid):
    """One row per clip, making series the resampling unit."""
    p,_,z = out
    before,loss0 = readout(base[0],ref)
    after,loss1 = readout(p,ref)
    mask = valid & (ref<3).all(-1)
    frames = mask.sum((1,2))
    def total(x,m=mask):
        return (x*m).sum((1,2))
    q = [frames,total((before==ref).all(-1)),total((after==ref).all(-1)),
         total((after!=before).any(-1)),total(loss1-loss0),
         total((p[...,:2]-base[0][...,:2]).abs().mean((-1,-2)))]
    sel = mask[:,:,::STRIDE]
    q.extend([total(sel,sel), total((z-base[2]).abs().mean(-1),sel)])
    t = torch.arange(z.size(2),device=z.device)*STRIDE
    future = pose[:,:,t+32]
    live = pose[:,:,t,7]>0
    xy = ((future[...,:2]/384).floor().long()+8).clamp(0,15)
    cell = xy[...,0]*16+xy[...,1]
    peers = (live & (future[...,7]>0))[:,None] & ~torch.eye(5,dtype=torch.bool,device=z.device)[None,:,:,None]
    peers = peers & sel[:,:,None]
    if hasattr(net,'peer'):
        def per_peer(plan):
            dist = net.peer(plan).log_softmax(-1)
            cost = -dist.gather(-1,cell.transpose(1,2)[:,None].expand(-1,5,-1,-1))
            return (cost.transpose(-1,-2)*peers).sum((1,2,3))
        q.extend([peers.sum((1,2,3)),per_peer(base[2]),per_peer(z)])
    return torch.stack(q,1)


def summarize(rows,series):
    data = torch.cat(rows).double().cpu().numpy()
    _,group = np.unique(series,return_inverse=True)
    by = np.zeros((group.max()+1,data.shape[1]))
    np.add.at(by,group,data)
    ix = np.random.default_rng(6601).integers(len(by),size=(5000,len(by)))
    sample = by[ix].sum(1)
    delta = (sample[:,1]-sample[:,2])*100/np.maximum(sample[:,0],1)
    n,a,b,c,loss,cam,slots,plan,*peer = data.sum(0).tolist()
    result = dict(frames=int(n),correct_pct=a*100/n,intervention_pct=b*100/n,
                  accuracy_gain_pp=(a-b)*100/n,ci95_pp=np.percentile(delta,[2.5,97.5]).tolist(),
                  changed_pct=c*100/n,delta_movement_nll=loss/n,
                  camera_mean_abs_change=cam/n,plan_mean_abs_change=plan/slots)
    if peer:
        result.update(peer_nll=peer[1]/peer[0],intervention_peer_nll=peer[2]/peer[0])
    return result


@torch.no_grad()
def probe(net,data):
    net.eval()
    feats,pose,action,valid = data.tensors
    ref = action[...,0,2:4]
    live = pose[:,:,:feats.size(2),7]>0
    ix = donor_rows(data.meta,live)
    rows = {k:[] for k in ('swap_all','disconnect','remove_first_16s','shuffle_plans',
                            'swap_one','swap_two','swap_three','swap_four')}
    for start in range(0,data.n,12):
        idx = slice(start,start+12)
        x,m = feats[idx],live[idx]
        donor = feats[ix[idx],torch.arange(5,device=x.device)]
        base = net(x,m)
        ok = valid[idx] & (m.sum(1,keepdim=True)>1)
        def record(key,out,eligible=ok):
            rows[key].append(stats(net,base,out,pose[idx],ref[idx],eligible))
        record('disconnect',net(x,m,comm=False))
        record('shuffle_plans',net(x,m,shuffle=True))
        # Remove the first half, then allow four seconds to settle before scoring.
        p,v,z = net(x[:,:,256:],m[:,:,256:])
        late = ok.clone()
        late[:,:,:320] = False
        record('remove_first_16s',(torch.cat((base[0][:,:,:256],p),2),v,
                                  torch.cat((base[2][:,:,:256//STRIDE],z),2)),late)
        # Each focal player retains their entire visual stream. Every other slot
        # gets a different same-side demonstration while retaining recipient masks.
        for key,seat in [('swap_all',None),('swap_one',0),('swap_two',1),
                         ('swap_three',2),('swap_four',3)]:
            parts = []
            for focal in range(5):
                keep = torch.arange(5,device=x.device)==focal
                if seat is not None:
                    keep = torch.arange(5,device=x.device)!=(focal+seat+1)%5
                y = torch.where(keep[None,:,None,None],x,donor)
                parts.append(tuple(a[:,focal] for a in net(y,m)))
            out = tuple(torch.stack(field,1) for field in zip(*parts))
            record(key,out)
    result = {k:summarize(v,[a[0] for a in data.meta]) for k,v in rows.items()}
    if not net.connected and result['swap_all']['plan_mean_abs_change']!=0:
        raise RuntimeError('cross-player leakage in the individual control')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--cache',default='squad65data')
    parser.add_argument('--labels',nargs='+',choices=['bc','ppo'],default=['bc'])
    args = parser.parse_args()
    if not args.name.isidentifier() or not args.cache.isidentifier():
        parser.error('invalid run or data path')
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    arm = ARMS[rank]
    root = Path('/out')/args.name/arm
    test = Demos(Path('/out')/args.cache,'test')
    for label in args.labels:
        net = policy(arm,root/f'{label}.pt')
        result = probe(net,test)
        result['parameters'] = sum(p.numel() for p in net.parameters())
        print(arm,label,result['swap_all'],flush=True)
        (root/f'{label}_probe.json').write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
