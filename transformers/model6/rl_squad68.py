"""Matched offline team experiments. Each GPU handles a separate policy or start group."""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import numpy as np
import torch

from .dm_steering import SteeredDecoder
from .executor_data import write
from .rl_pilot import ASSET, Renderer
from .rl_squad67 import SOURCE
from .round_env import load_scenes
from .single_live import Eyes,SharedNoise
from .slow_report import load
from .squad65_hud import TeamHUD
from .squad65_play import play
from .squad66 import Joint
from .squad67 import TeamPolicy
from .squad68_keys import KeyState
from .team_env import TEAM_BUILD, TeamWorlds

ROOT = Path('/out/squad68')
NIGHT = Path('/out/squad67night')
PREVIOUS = dict(early='wave0',middle='wave1',bc='wave8',tdm='rl_tdm',final='rl_final')


class FlowEyes(Eyes):
    """Keep the additive screen-motion component of the visual trunk for interventions."""
    def step(self):
        def remember(_,inputs,result):
            self.component = result[:,0]
        handle = self.net.motion_proj.register_forward_hook(remember)
        try:
            return super().step()
        finally:
            handle.remove()

    def controls(self):
        h,x = super().controls()
        if self.no_flow:
            h = h - self.component
        return h,x


def reference(name):
    if name in ('joint','reset'):
        net = Joint('joint')
        state = load(SOURCE)
    elif name in PREVIOUS:
        net = TeamPolicy()
        state = load(NIGHT/(PREVIOUS[name]+'.pt'))
    else:
        from .squad68_fit import model
        net = model(name)
        state = load(ROOT/(name+'.pt'))
    net.load_state_dict(state['net'])
    net.arm = name
    return net


class Probe:
    def __init__(self,mode,save,eye,net):
        self.mode,self.save,self.eye = mode,save,eye
        self.motion = []
        self.features,self.angles = [],[]
        self.keys = KeyState(net.transitions) if hasattr(net,'transitions') and 'iid' not in mode else None

    def configure(self,decode):
        cfg = decode.cfg
        if 'free' in self.mode:
            cfg = replace(cfg,damping=0.)
        if 'raw' in self.mode:
            cfg = replace(cfg,damping=0.,smooth=0.)
        draw = decode.decoder
        if 'hold' in self.mode:
            draw = SharedNoise(draw.decoder)
        self.draw = draw
        print('DECODER',cfg,draw.decoder,flush=True)
        return SteeredDecoder(cfg,draw,decode.velocity,decode.threshold)

    def predict(self,p,x,live,fresh):
        if self.save:
            self.features.append(x)
            self.motion.append(self.eye.component.clone())
        if isinstance(self.draw,SharedNoise):
            self.draw.fresh = fresh
        return self.keys.apply(p,fresh) if self.keys is not None else p

    def observe(self,p,u):
        if self.keys is not None:
            self.keys.record(u)
        self.angles.append(torch.stack([a[...,:2].sum(-2) for a in (p,u)],-2))

    def finish(self,trace):
        a = torch.stack(self.angles,1).unflatten(0,trace.shape[:2])
        live = trace[...,12]>0
        pair = live[:,:,:-1] & live[:,:,1:] & (trace[:,:,1:,17]==0)
        real = (trace[:,:,1:,3:5]-trace[:,:,:-1,3:5]+180)%360-180
        v = torch.cat((a[:,:,:-1],real.unsqueeze(-2)),-2).norm(dim=-1)
        def speed(mask):
            return [round(x,3) for x in (16*v[mask].mean(0)).tolist()] if mask.any() else []
        vis = trace[:,:,:-1,7]>0
        stats = dict(all=speed(pair),visible=speed(pair & vis),other=speed(pair & ~vis),
                     first=speed(pair & (trace[:,:,:-1,17]>0)))
        return a,stats


@torch.no_grad()
def evaluate(args,rank):
    bank = load_scenes()
    with Renderer(TEAM_BUILD/'libeval.so',ASSET,'de_dust2',args.worlds*5,backend='optix') as r:
        dm = TeamWorlds(r,bank,args.worlds,dm=True,seats=5,spacing=800,reaction=12,inplace=True)
        rd = TeamWorlds(r,bank,args.worlds,dm=False,seats=5,inplace=True)
        eye,hud = FlowEyes(dm,rolling=True),TeamHUD('cuda')
        for spec in args.arms[rank::4]:
            name,*mods = spec.split('_')
            net = reference(name).cuda().eval()
            eye.rolling = name!='reset'
            eye.no_flow = 'still' in mods
            act = net.act
            if 'noplan' in mods:
                net.act = lambda x,z,age: act(x,torch.zeros_like(z),torch.zeros_like(age))
            if 'wrong' in mods:
                net.act = lambda x,z,age: act(x,z.roll(5,0),age)
            for kind in args.modes:
                seed = args.seed+['dm','late','full'].index(kind)
                path = ROOT/args.run/f'{spec}_{kind}_{seed}.npz'
                if path.exists():
                    raise FileExistsError(path)
                probe = Probe(mods,args.save,eye,net)
                trace,start,_,info = play(dm if kind=='dm' else rd,eye,hud,net,kind,seed,
                                           comm='solo' not in mods,probe=probe)
                a,stats = probe.finish(trace)
                if args.save:
                    x = torch.stack(probe.features,1).unflatten(0,trace.shape[:2])
                    motion = torch.stack(probe.motion,1).unflatten(0,trace.shape[:2])
                    write(path.with_suffix('.pt'),dict(x=x.cpu(),flow=motion.cpu(),live=(trace[...,12]>0).cpu(),
                                                       fresh=(trace[...,17]>0).cpu()))
                np.savez_compressed(path,start=start.cpu().numpy(),trace=trace.cpu().numpy(),
                                    angles=a.cpu().numpy(),info=json.dumps(info))
                print('RESULT',spec,kind,stats,info,flush=True)
            del net


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['eval','fit','empty'])
    parser.add_argument('run')
    parser.add_argument('arms',nargs='+')
    parser.add_argument('--seed',type=int,default=679000)
    parser.add_argument('--worlds',type=int,default=12)
    parser.add_argument('--modes',nargs='+',choices=['dm','late','full'],default=['dm'])
    parser.add_argument('--save',action='store_true')
    parser.add_argument('--epochs',type=int,default=3)
    args = parser.parse_args()
    if not all(name.isidentifier() for name in [args.run,*args.arms]):
        parser.error('invalid run or arms')
    (ROOT/args.run).mkdir(exist_ok=True,parents=True)
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    torch.manual_seed(6800)
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.stage=='fit':
            from .squad68_fit import run
            run(args.arms[rank::4],args.epochs)
        elif args.stage=='empty':
            from .squad68_empty import run
            run(ROOT/args.run,args.arms,rank)
        else:
            evaluate(args,rank)


if __name__=='__main__':
    main()
