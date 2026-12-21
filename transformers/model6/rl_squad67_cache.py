"""Streaming, map-aware team features. Keep the 15 previous frames at every layer."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
import json
import os
from pathlib import Path
import random
import time
from types import SimpleNamespace

import numpy as np
import torch

from .executor_data import ASSET, BUILD, BITS, Display, Renderer, WORK, write
from .fast import capture
from .mixed import view_status
from .rl_squad67_index import ROOT, boundaries
from .seven import load_replay
from .single_live import Eyes
from .squad65_hud import TeamHUD
from .student_data import split_status
from .wsd_motion import FusedMotion

BATCH = 64
WAVES = 9


def partitions(rows):
    # Front-load a manageable, representative first optimizer run. Every demo belongs
    # to exactly one wave. Later waves mix all maps before updating the policy.
    rng = random.Random(6700)
    result = [[] for _ in range(WAVES)]
    for name in sorted({r['map'] for r in rows}):
        demos = [r for r in rows if r['map']==name and r['split']=='train']
        rng.shuffle(demos)
        result[0].extend(demos[:4])
        rest = demos[4:]
        for j in range(1,WAVES):
            result[j].extend(rest[len(rest)*(j-1)//(WAVES-1):len(rest)*j//(WAVES-1)])
    return result


def lanes(rows):
    rank = [[] for _ in range(4)]
    size = [0]*4
    for row in sorted(rows,key=lambda x:-x['frames']):
        lane = min(range(4),key=size.__getitem__)
        rank[lane].append(row)
        size[lane] += row['frames']
    return [sorted(l,key=lambda x:x['map']) for l in rank]


def prepare(row,limit=None):
    demo,mouse,keys,status = load_replay(row,0)
    p = demo.state[:,:90].reshape(-1,10,9)
    live,cuts = boundaries(demo.tick,demo.round,demo.ids,p)
    slot,t = np.where(live.T)
    if limit:
        slot,t = slot[:limit],t[:limit]
    # Order frames by player and time. Reset on a discontinuity or a new life.
    start = np.isin(t,cuts) | np.r_[True,(np.diff(t)!=1)|(np.diff(slot)!=0)]
    index = np.arange(len(t))
    age = index-np.maximum.accumulate(index*start)
    scene = np.concatenate((demo.state[t],slot[:,None]),-1,dtype=np.float32)
    hud = view_status(status,t,slot)
    valid = demo.valid.all(-1)
    if valid.sum()!=row['frames'] or (valid & ~live).any():
        raise ValueError('bad native coverage')
    flags = ((keys[...,None]>>np.asarray(BITS,np.uint64)) & 1).astype(np.int32)
    axes = flags[...,:4:2]+2*flags[...,1:4:2]
    action = np.concatenate((mouse,axes,flags[...,4:]),-1,dtype=np.float32)
    action[~valid] = 0.
    if not np.isfinite(action).all():
        raise ValueError('invalid native controls')
    result = dict(sha=row['sha'],frames=row['frames'],pose=torch.from_numpy(p.copy()),
                  valid=torch.from_numpy(valid),action=torch.from_numpy(action))
    return (result,torch.from_numpy(t),torch.from_numpy(slot),
            [torch.from_numpy(v).pin_memory() for v in (scene,hud,age)])


def stream(rows,limit=None):
    with ThreadPoolExecutor(1) as pool:
        it = iter(rows)
        task = pool.submit(prepare,next(it),limit)
        for row in it:
            item = task.result()
            task = pool.submit(prepare,row,limit)
            yield item
        yield task.result()


def observe(net,patches,flow,age,cache):
    # One packed causal tile. The first 60 KV slots hold the prior fifteen frames.
    n = len(age)
    f = net.vis_norm(patches)+net.position
    vis = net.pool(net.queries.expand(n,-1,-1),f,f,need_weights=False)[0]
    x = torch.cat((vis,net.decision.weight[0].expand(n,1,-1)),1).reshape(1,n*4,-1)
    q = torch.arange(n*4,device=age.device)
    k = torch.arange(n*4+60,device=age.device)-60
    pos = age.repeat_interleave(4)
    mask = (k[None,:]<=q[:,None]) & (k[None,:]//4 >= (q//4-pos.clamp(max=15))[:,None])
    phase = pos[None,None,:,None]*net.freq
    cs,sn = phase.cos(),phase.sin()
    for i,layer in enumerate(net.blocks):
        x = layer(x,cs,sn,mask,cache[i],q[None]+60)
    # Batches are at least 16 frames, so these two slices never overlap.
    cache[..., :60,:].copy_(cache[..., -60:,:])
    h = net.final(x[0,3::4])
    h = h+net.regions.out(net.regions.read(h,f).flatten(1))
    return h+net.motion_proj(flow.masked_fill((age==0)[:,None],0.))


class PackedEyes:
    @torch.no_grad()
    def __init__(self):
        self.rgb = torch.zeros(BATCH,240,320,3,device='cuda',dtype=torch.uint8)
        self.pair = torch.zeros(BATCH+1,240,320,3,device='cuda',dtype=torch.uint8)
        self.age = torch.arange(BATCH,device='cuda')
        self.state = torch.zeros(BATCH,108,device='cuda')
        self.hud = TeamHUD('cuda')
        self.dust = self.hud.radar.clone()
        eye = self.eye = Eyes(SimpleNamespace(n=BATCH,rgb=self.rgb),rolling=True)
        self.motion = FusedMotion('cuda',grid=True)
        self.cache = torch.zeros(8,2,1,2,4*BATCH+60,64,device='cuda',dtype=torch.bfloat16)
        for _ in range(3):
            self.step()
        self.encode = capture(self.step)

    def set_map(self,name,roads):
        if name=='de_dust2':
            self.hud.radar.copy_(self.dust)
        else:
            grid = np.asarray(roads[name]).reshape(48,48).T[::-1]
            self.hud.radar.copy_(torch.tensor(np.where(grid,88,23),device='cuda',dtype=torch.uint8)[...,None])

    def step(self):
        self.hud(self.rgb,self.state[:,:90].reshape(-1,10,9),self.state[:,107].long())
        self.pair[1:].copy_(self.rgb)
        flow = self.motion.clip(self.pair)[1:]
        self.pair[0].copy_(self.rgb[-1])
        patches = self.eye.encoder(self.rgb).bfloat16()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h = observe(self.eye.net,patches,flow,self.age,self.cache)
        local,_ = self.eye.local_features(patches)
        return torch.cat((h,local),-1).bfloat16()

    @torch.no_grad()
    def check(self):
        # Compare two calls, including a cut in the second block, with the established
        # 16-frame sliding window implementation on single continuous sequences.
        p = torch.randn(128,300,384,device='cuda',dtype=torch.bfloat16)
        f = torch.randn(128,440,device='cuda')
        f[[0,81]] = 0.
        t = torch.cat((torch.arange(81),torch.arange(47))).cuda()
        net = self.eye.net
        with torch.autocast('cuda',dtype=torch.bfloat16):
            actual = torch.cat([observe(net,a,b,c,self.cache) for a,b,c in zip(p.chunk(2),f.chunk(2),t.chunk(2))])
            ref = torch.cat([net.observe(p[None,a:b],None,None,motion=f[None,a:b])[0]
                             for a,b in [(0,81),(81,128)]])
        err = (actual-ref).norm()/ref.norm()
        print('rolling relative error',float(err),flush=True)
        if not torch.isfinite(err) or err>.025:
            raise RuntimeError('rolling visual mismatch')

    @torch.no_grad()
    def extract(self,renderer,display,sample):
        result,t,slots,data = sample
        state,hud,age = (x.cuda(non_blocking=True) for x in data)
        out = state.new_empty(len(state),519,dtype=torch.bfloat16)
        for i in range(0,len(state),BATCH):
            block = slice(i,i+BATCH)
            s = state[block]
            extra,items = split_status(hud[block])
            self.state[:len(s)].copy_(s)
            self.age[:len(s)].copy_(age[block])
            rgb = renderer(s,sequence=len(s),items=items)
            self.rgb[:len(s)].copy_(display(rgb,extra=extra))
            out[block].copy_(self.encode()[:len(s)])
        if not torch.isfinite(out).all():
            raise ValueError('nonfinite rolling features')
        features = out.new_zeros(*result['valid'].shape,519)
        features[t.cuda(),slots.cuda()] = out
        result.update(features=features.cpu(),live=len(state))
        return result


def run(index,wave,rank,smoke=False):
    rows = partitions(index['items'])[wave]
    if wave==0:
        rows = [r for r in index['items'] if r['split']=='dev']+rows
    rows = [r for r in lanes(rows)[rank] if not (ROOT/(r['sha']+'.pt')).exists() or smoke]
    if not rows:
        return
    eye = PackedEyes()
    eye.check()
    start = time.monotonic()
    count = 0
    for name,group in groupby(rows,key=lambda r:r['map']):
        batch = list(group)
        eye.set_map(name,index['roads'])
        asset = ASSET if name=='de_dust2' else Path('/seven/maps')/name/(name+'.cs2map')
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        with Renderer(BUILD/'libm6render.so',asset,name,BATCH,backend='optix') as r:
            display = Display(r,WORK,mesh=True)
            selected = batch[:1] if smoke else batch
            for sample in stream(selected,2048 if smoke else None):
                item = eye.extract(r,display,sample)
                if not smoke:
                    write(ROOT/(item['sha']+'.pt'),item)
                count += item['live']
                elapsed = time.monotonic()-start
                print('CACHE',rank,wave,name,item['sha'][:8],item['live'],count,round(elapsed,1),
                      round(count/elapsed),'fps',flush=True)
                del item,sample
    del eye


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wave',type=int,choices=range(WAVES),default=0)
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(json.loads((ROOT/'index.json').read_text()),args.wave,rank,args.smoke)
