"""Generate offline examples from D. Only the data collector runs its controller."""
import argparse
import os
from pathlib import Path

import torch

from .decoder import Decoder
from .dm_joint import RecordedDraw
from .dm_steering import Steering
from .dm_transfer import Transfer
from .executor_data import backbone, write
from .fast import capture
from .rl_dm_cache import environment
from .rl_dm_score import make_actor, make_steering
from .rl_encounters import evaluate
from .rl_pilot import ASSET, Renderer
from .round_policy import DECODER, checkpoint_path
from .route_dm import BASE, WORLDS
from .slow_report import load
from .team_env import TEAM_BUILD
from .team_policy import Network

REFERENCE = BASE['D']


def settings():
    return argparse.Namespace(**load(checkpoint_path(REFERENCE))['dm'])


def decoder(cfg):
    return Decoder(temp=cfg.temp,sigma=cfg.sigma,hold=DECODER.hold)


def sensory(point, score, threshold, scope):
    """Continuous local RGB and ViT observations. No action logits or hard gate."""
    x,y,d = point.unbind(-1)
    margin = score-threshold
    strength = (margin*4).sigmoid()
    pos = torch.stack(((x-160)/16, (y-120)/16, d), -1).clamp(-12.,12.)
    return torch.cat((pos*strength[:,None],strength[:,None],margin[:,None].clamp(-4,4),
                      scope[:,None].clamp(-6,6), torch.ones_like(score[:,None])), -1)


class Collector:
    def __init__(self,actor,base,draw,cfg):
        self.actor,self.base,self.draw,self.cfg = actor,base,draw,cfg
        self.bc = backbone()
        self.cache = self.bc.new_cache(WORLDS,torch.bfloat16)
        self.reset = torch.ones(WORLDS,device='cuda',dtype=torch.bool)
        # Reuse D's frozen patch encoder and image motion.
        patches,flow = actor.decide()[-1][:2]
        def observe():
            with torch.autocast('cuda',dtype=torch.bfloat16):
                h = self.bc.observe(patches[:,None],None,None,cache=self.cache,
                                    reset=self.reset,motion=flow[:,None].masked_fill(self.reset[:,None,None],0))
            return h[:,0].bfloat16()
        for _ in range(3):
            observe()
        self.encode = capture(observe)

    def start(self):
        for v in [*self.cache,*self.actor.cache]:
            v.zero_()
        self.rows = []
        self.base.reset_match()

    def __call__(self,controls,generator,fresh,confidence):
        self.reset.copy_(fresh | (len(self.rows)%16==0))
        h = self.encode().clone()
        u = self.base(controls,generator,fresh,confidence)
        scope = self.base.head.scope(self.actor.extra[0])
        x = sensory(self.actor.point,confidence,self.cfg.threshold,scope)
        self.rows.append((h,x,fresh,self.draw.params))
        return u


@torch.no_grad()
def collect(root,rank,count):
    cfg = settings()
    print('teacher',REFERENCE,decoder(cfg),cfg.threshold,cfg.gate,cfg.steering,flush=True)
    with Renderer(TEAM_BUILD/'libeval.so',ASSET,'de_dust2',WORLDS,backend='optix') as r:
        env = environment(r,WORLDS,True,12,True,'normal')
        actor = make_actor(Network(REFERENCE).requires_grad_(False),env.rgb,cfg.local,cfg,record=True)
        draw = RecordedDraw(decoder(cfg))
        base = make_steering(actor,draw,Steering(**cfg.steering),cfg.temporal_head,cfg)
        collector = Collector(actor,base,draw,cfg)
        for i in range(count):
            seed = 1641000+4*i+rank
            collector.start()
            profile = Transfer(env,1+seed%4,4,seed,'both')
            evaluate(env,actor,seed,root,str(seed),steering=collector,transfer=profile)
            data = {k:torch.stack(v,1).cpu() for k,v in zip(('h','local','fresh','target'),zip(*collector.rows))}
            write(root/f'teacher{i}_{rank}.pt',dict(**data,seed=seed,teacher=REFERENCE))
            print('saved teacher',seed,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--count',type=int,default=3)
    args = p.parse_args()
    if not args.name.isidentifier() or args.count<1:
        p.error('supply a cache name and a positive count')
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    torch.manual_seed(6400)
    root = Path('/out')/args.name
    root.mkdir(exist_ok=True)
    if list(root.glob(f'teacher*_{rank}.pt')):
        raise FileExistsError(root)
    with torch.cuda.stream(torch.cuda.Stream()):
        collect(root,rank,args.count)
