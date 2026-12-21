"""Test one-second rolling attention and region access on real held-out recordings."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .mixed import Video
from .single_live import Eyes


class Readout(nn.Module):
    """Same new head and same initialization in each arm. No slow plan or game state."""
    def __init__(self,recurrent=False):
        super().__init__()
        self.norm = nn.LayerNorm(512)
        self.tile = nn.Sequential(nn.LayerNorm(128),nn.Linear(128,16),nn.SiLU())
        self.model = nn.Sequential(nn.Linear(512+7+12*16,256),nn.SiLU(),nn.Linear(256,8))
        if recurrent:
            self.rnn = nn.GRU(256,256,batch_first=True)

    def forward(self,h,local,tiles):
        x = torch.cat((self.norm(h.float()),local.float(),self.tile(tiles.float()).flatten(-2)),-1)
        h = self.model[1](self.model[0](x))
        if hasattr(self,'rnn'):
            h = h+self.rnn(h)[0]
        p = self.model[-1](h)
        return p[...,:6].unflatten(-1,(2,3)),p[...,6:]


@torch.no_grad()
def extract(video,eye,rolling,regions,continuous_motion):
    # All four arms use the same frozen RGB networks as the actual 6.6 actor.
    rows = []
    for rgb in video.rgb:
        eye.rgb.copy_(torch.tensor(rgb,device='cuda'))
        p = eye.encoder(eye.rgb).bfloat16()
        flow = eye.motion.clip(eye.rgb)
        if not continuous_motion:
            flow[::16] = 0.
        size = 64 if rolling else 16
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h,tiles = eye.net.observe(p.view(-1,size,300,384),None,None,
                                       motion=flow.view(-1,size,440),return_tiles=True)
        local,_ = eye.local_features(p)
        t = tiles.reshape(64,12,128).bfloat16()
        rows.append((h.reshape(64,512).bfloat16(),local.bfloat16(),t if regions else torch.zeros_like(t)))
    features = tuple(torch.stack(v) for v in zip(*rows))
    # Same paired recordings and recorded two half-interval labels on both splits.
    keys = torch.tensor(video.keys[:,:,0,:4],device='cuda').long()
    target = keys[...,::2]+2*keys[...,1::2]
    mouse = torch.tensor(video.mouse,device='cuda').float().sum(-2)
    return (*features,target,mouse)


def evaluate(net,data):
    with torch.no_grad():
        h,local,tiles,ref,cam = data
        k,m = net(h,local,tiles)
        t = torch.arange(h.size(1),device=h.device)
        ok = (ref<3).all(-1) & (t>=16)
        acc = (ref==k.argmax(-1)).all(-1)
        cost = F.cross_entropy(k.flatten(0,-2),ref.masked_fill(ref>=3,-1).flatten(),
                               ignore_index=-1,reduction='none').view_as(ref).sum(-1)
        error = (m-cam).norm(dim=-1)
        metrics = {}
        for name,subset in [('all',ok),('boundary',ok & (t%16==0)),('interior',ok & (t%16!=0))]:
            metrics[name] = dict(n=int(subset.sum()),move_pct=100*acc[subset].float().mean().item(),
                                 movement_nll=cost[subset].mean().item(),camera_mae=error[subset].mean().item())
        return metrics


def train(data,held,seed,recurrent):
    torch.manual_seed(seed)
    net = Readout(recurrent).cuda()
    optimizer = torch.optim.AdamW(net.parameters(),lr=.0006,weight_decay=.01,fused=True)
    for epoch in range(10):
        for ids in torch.randperm(len(data[0]),device='cuda').split(16):
            h,local,tiles,target,cam = (x[ids] for x in data)
            key,mouse = net(h,local,tiles)
            nll = F.cross_entropy(key.flatten(0,-2),target.masked_fill(target>=3,-1).flatten(),ignore_index=-1)
            loss = nll+F.smooth_l1_loss(mouse,cam,beta=.25)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return evaluate(net,held)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--isolate',action='store_true')
    args = parser.parse_args()
    if not args.name.isidentifier():
        parser.error('invalid run')
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    torch.set_float32_matmul_precision('high')
    rolling,tiles = bool(rank//2),bool(rank%2)
    continuous_motion,recurrent = rolling,False
    if args.isolate:
        rolling,tiles = bool(rank%2),False
        recurrent = rank>=2
        continuous_motion = rolling if recurrent else not rolling
    out = Path('/out')/args.name
    videos = [Video(Path('/work/paired_dust')/split) for split in ('train','dev')]
    demos = [{x[0][0] for x in v.clips} for v in videos]
    if demos[0]&demos[1]:
        raise ValueError('recording overlap')
    with torch.cuda.stream(torch.cuda.Stream()):
        eye = Eyes(SimpleNamespace(n=64,rgb=torch.zeros(64,240,320,3,dtype=torch.uint8,device='cuda')))
        data = [extract(v,eye,rolling,tiles,continuous_motion) for v in videos]
        results = [train(*data,seed,recurrent) for seed in (66,166,266)]
        average = {k:{m:float(np.mean([r[k][m] for r in results])) for m in results[0][k]}
                   for k in results[0]}
        record = dict(rolling=rolling,tiles=tiles,continuous_motion=continuous_motion,
                      recurrent=recurrent,demos=list(map(len,demos)),
                      clips=[len(v.clips) for v in videos],mean=average,seeds=results)
        print(rank,record['mean'],flush=True)
        idx = rank+4*int(args.isolate)
        (out/f'vision{idx}.json').write_text(json.dumps(record,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
