"""Train controlled variants and measure them on matched simulator and demo trajectories."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
import math
import os
import random
import time

import numpy as np
import torch

from . import quick_play as live
from . import quick_team as qt
from . import squad69_stream as feed
from .team_study import ROOT,CACHE,SPLITS
from .team_study_net import Study,build
from .squad65_play import play
from .squad69_eval import Camera
from .sound_live import ListeningCamera


def read(split,k):
    path = CACHE/f'{split}{k}.pt'
    # Pull each page through the host page cache before the GPU transfer.
    pair = torch.load(path,weights_only=True,map_location='cpu',mmap=True)
    for name in ('human','native'):
        for tensor in pair[name].values():
            if tensor.numel()>4096:
                tensor.view(torch.uint8).numpy().reshape(-1)[::4096].sum()
    return pair


def batches(split,order):
    with ThreadPoolExecutor(2) as pool:
        pending = deque()
        nxt = 0
        for k in order:
            while nxt<len(order) and len(pending)<4:
                pending.append(pool.submit(read,split,order[nxt]))
                nxt += 1
            pair = pending.popleft().result()
            yield qt.batch(split,k,pair)


def optimizer(net):
    groups = {}
    for name,p in net.named_parameters():
        if p.requires_grad:
            rate = .0001 if name.startswith('planner.') else .0004
            groups.setdefault((rate,.05 if p.ndim>1 else 0.),[]).append(p)
    return torch.optim.AdamW([dict(params=g,peak=lr,lr=lr,weight_decay=wd)
                               for (lr,wd),g in groups.items()],betas=(.9,.95),fused=True)


def schedule(steps,seed,smoke):
    rng = random.Random(seed)
    count = 16 if smoke else math.prod(SPLITS['train'])
    return [k for _ in range(math.ceil(steps/count)) for k in rng.sample(range(count),count)][:steps]


def train(net,folder,args,tag):
    opt = optimizer(net)
    order = schedule(args.steps,args.seed,args.smoke)
    cfg = dict(seed=args.seed,steps=args.steps,tag=tag,smoke=args.smoke,
               schedule=hashlib.sha256(json.dumps(order).encode()).hexdigest())
    cursor = 0
    latest = folder/'latest.pt'
    if latest.exists():
        saved = torch.load(latest,map_location='cpu',weights_only=True,mmap=True)
        if cfg!=saved['config']:
            raise ValueError('Mismatched schedule')
        net.load_state_dict(saved['net'])
        opt.load_state_dict(saved['optimizer'])
        cursor = saved['step']
        del saved
    qt.log(folder,'start',config=cfg,cursor=cursor,gpu=torch.cuda.current_device(),
           params=sum(p.numel() for p in net.parameters() if p.requires_grad))
    last = time.monotonic()
    scores = []
    for i,d in enumerate(batches('train',order[cursor:]),cursor+1):
        frac = i/args.steps
        mult = min(1.,.1+.9*i/80,max(.1,1.-.9*(frac-.8)/.2))
        for g in opt.param_groups:
            g['lr'] = g['peak']*mult
        opt.zero_grad(set_to_none=True)
        loss,stats,*unused = qt.compute(net,d)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        scores.append(torch.cat([stats,norm.detach().reshape(1)]))
        del loss,d,unused
        save = i==args.steps or i%1024==0
        if i in (cursor+1,cursor+10,args.steps) or i%50==0 or save:
            stats = torch.stack(scores).mean(0).tolist()
            qt.log(folder,'fit',step=i,ms=round(1000*(time.monotonic()-last)/len(scores),2),
                   losses=stats,gb=round(torch.cuda.max_memory_allocated()/1e9,2))
            scores.clear()
            last = time.monotonic()
        if save:
            state = dict(net=net.state_dict(),config=cfg,step=i)
            if i==args.steps or i==1024:
                qt.store(folder/f'step{i}.pt',state)
            if i!=args.steps:
                qt.store(latest,dict(state,optimizer=opt.state_dict()))
            last = time.monotonic()
    qt.log(folder,'trained',step=args.steps)


@torch.no_grad()
def audit(net,folder,args):
    net.eval()
    live.replay(net,folder,args,inject=True)
    count = 2 if args.smoke else math.prod(SPLITS[args.split])
    reference = []
    for mode in args.probes:
        if mode in ('ears','personal','frame_only','no_visual','no_sound') and not isinstance(net,Study):
            continue
        qt.evaluate(net,folder,args.steps,count,mode,reference if args.probes[0]=='normal' else None,
                    split=args.split,batches=batches(args.split,list(range(count))))
    net.eval()


class Control:
    def __init__(self,mode):
        self.mode = mode

    def configure(self,decoder):
        return decoder

    def predict(self,p,*_):
        if self.mode.startswith('cool'):
            return torch.cat((p[...,:2],2*p[...,2:8],p[...,8:]),-1)
        return p

    def observe(self,*_):
        pass


@torch.no_grad()
def matches(net,folder,args,tag,rank):
    n = args.worlds
    vision = feed.encoder(feed.VISION)
    hud = feed.TeamHUD('cuda')
    net.eval()
    with feed.Renderer(feed.TEAM_BUILD/'libeval.so',feed.ASSET,'de_dust2',n*5,backend='optix') as r:
        bank = feed.load_scenes()
        for kind in args.kinds:
            dm = kind=='dm'
            net.max_groups = 120 if dm else 312
            settings = dict(spacing=800,reaction=12) if dm else {}
            env = feed.TeamWorlds(r,bank,n,dm=dm,seats=5,inplace=True,**settings)
            camera = Camera if tag=='archive' else live.SharedCamera if isinstance(net,Study) else ListeningCamera
            eye = camera(env,net,vision)
            try:
                for mode in args.modes:
                    net.mode = mode.removeprefix('cool_') if mode!='cool' else 'normal'
                    if net.mode in ('mute','ears'):
                        # The stereo branch is inside a CUDA graph. Change its input
                        # in the host-to-device copy instead of changing Python state.
                        eye.audio_intervention = net.mode
                        net.mode = 'normal'
                    else:
                        eye.audio_intervention = 'normal'
                    for block in (args.blocks[rank::4] if args.parallel else args.blocks):
                        dest = folder/f'{kind}-{args.steps}-{mode}-{block}.npz'
                        if dest.exists():
                            continue
                        seed = 19380000+block*100
                        tr,initial,_,info = play(env,eye,hud,net,kind,seed,probe=Control(mode),
                                                 benchmark_steps=40 if args.smoke else None)
                        with dest.with_suffix('.partial').open('wb') as fp:
                            np.savez(fp,trace=tr.cpu().numpy(),initial=initial.cpu().numpy(),info=json.dumps(info))
                        dest.with_suffix('.partial').replace(dest)
                        qt.log(folder,'match',step=args.steps,block=block,mode=mode,**info)
                        if args.smoke:
                            break
            finally:
                if hasattr(eye,'close'):
                    eye.close()
            del eye,env
            gc.collect()
            torch.cuda.empty_cache()


def main(rank):
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['fit','eval','smoke','full','recorded','realaudio'])
    parser.add_argument('name')
    parser.add_argument('--arms',nargs='+',required=True)
    parser.add_argument('--steps',type=int,default=3072)
    parser.add_argument('--seed',type=int,default=1919)
    parser.add_argument('--split',choices=['dev','test'],default='dev')
    parser.add_argument('--modes',nargs='*',default=['cool'])
    parser.add_argument('--blocks',nargs='+',type=int,default=[101,102,103])
    parser.add_argument('--kinds',nargs='+',choices=['dm','full','late'],default=['dm'])
    parser.add_argument('--probes',nargs='*',default=['normal'])
    parser.add_argument('--worlds',type=int,default=6)
    parser.add_argument('--stereo',action='store_true',required=True)
    parser.add_argument('--parallel',action='store_true')
    parser.add_argument('--until',type=int)
    parser.add_argument('--deadline',type=int)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--pro',action='store_true')
    parser.add_argument('--context',type=int,default=192)
    args = parser.parse_args()
    args.smoke = args.stage=='smoke'
    assert args.name.isidentifier() and all(arm.isidentifier() for arm in args.arms)
    qt.CACHE = CACHE
    if args.stage=='full':
        from .team_study_full import train_full
        train_full(rank,args)
        return
    if args.stage in ('recorded','realaudio'):
        from .team_study_audio import run
        run(rank,args)
        return
    assert len(args.arms)==(1 if args.parallel else 4)
    if args.parallel:
        assert args.stage=='eval'
    tag = args.arms[0] if args.parallel else args.arms[rank]
    folder = ROOT/args.name/tag
    folder.mkdir(exist_ok=True,parents=True)
    net = build(tag,args.seed).cuda()
    if isinstance(net,Study):
        net.stream = live.Live
    src = folder/f'step{args.steps}.pt'
    if tag=='archive':
        src = qt.OUT/'static01/B_static_sim/step4096.pt'
    if args.stage=='eval' or src.exists():
        state = torch.load(src,map_location='cpu',weights_only=True,mmap=True)
        if tag!='archive':
            assert state['step']==args.steps and state['config']['tag']==tag
            if args.stage=='fit':
                assert state['config']['seed']==args.seed
        net.load_state_dict(state['net'],strict=True)
        del state
    else:
        train(net,folder,args,tag)
    torch.cuda.empty_cache()
    if args.probes and (rank==0 or not args.parallel):
        audit(net,folder,args)
    if args.modes:
        matches(net,folder,args,tag,rank)
