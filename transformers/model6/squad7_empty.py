"""Paired 20-second cold starts on the 208 archived Dust II solo worlds."""
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import squad66
from .executor_data import ASSET, BUILD, WORK, VISION, Display, Renderer, read, write
from .executor_eval import compile_bridge,start
from .executor_report import bootstrap
from .rl_dm_routes import ROUTES
from .rl_single_cache import decoder
from .rl_squad7 import build,load,ARMS,CONTROLS,LITE,STATIC_SIM
from .roam_eval import rollout
from .roam_live import Trial
from .roam_report import measures
from .single import SOURCE,CHANNELS
from .squad65_hud import TeamHUD
from .squad69_eval import Camera
from .student_data import encoder
from .teacher_loop import StateArena

NAMES = ('base',*ARMS,*CONTROLS,'A_off','B_off','G_off','B_hold','B_slow')
EXTRA = (*LITE,'B_gruoff','B_inputoff')


def labels(args):
    if args.suite=='empty_check':
        return ('B_static',*STATIC_SIM,'B_static_sim_cool','B_limit_sim_cool')
    if args.suite in ('static','empty_static'):
        return ('B_static',*STATIC_SIM)
    return NAMES+EXTRA if args.suite=='lite' else NAMES


class Solo:
    def __init__(self,env,net,vision,hud):
        self.env,self.eye,self.hud = env,Camera(env,net,vision),hud
        self.live = torch.zeros(env.n,5,dtype=torch.bool,device='cuda')
        self.live[:,0] = True
        self.ids = torch.zeros(env.n,dtype=torch.long,device='cuda')
        self.ctl = net.stream(net,env.n)
        self.base = self
        self.decoder = decoder(self.eye.cfg)

    def reset(self,seed):
        self.rng = torch.Generator(device='cuda').manual_seed(seed)
        self.eye.begin()

    def __call__(self,fresh):
        self.hud(self.eye.rgb,self.env.observe()[:,:90].reshape(-1,10,9),self.ids)
        self.eye.reset.copy_(fresh)
        h,x = self.eye.controls()
        f = torch.cat((h,x.bfloat16()),-1)
        slots = F.pad(f[:,None],(0,0,0,4))
        p,_ = self.ctl(slots.flatten(0,1),self.live.flatten(),fresh.repeat_interleave(5))
        u = self.decoder(p[::5].split(CHANNELS,-1),self.rng)
        u[...,7:] = 0  # solo evaluator issues movement and camera only
        if hasattr(self.ctl,'observe_action'):
            self.ctl.observe_action(F.pad(u[:,None],(0,0,0,0,0,4)).flatten(0,1))
        return u


@torch.no_grad()
def run(root,rank,args):
    folder = root/f'empty{args.until}'
    folder.mkdir(exist_ok=True)
    ref = load(SOURCE/'test_control.pt')
    ds = read(SOURCE,'test')
    n,i = 64,64*rank
    idx = torch.arange(i,i+n,device='cuda').clamp_max(len(ds['names'])-1)
    size = min(n,len(ds['names'])-i)
    if ref['names']!=ds['names'] or size<=0:
        raise ValueError('unmatched solo starts')
    squad66.MAX_GROUPS = 40
    vision,hud = encoder(VISION),TeamHUD('cuda')
    base = load(root/'resume.pt')
    with Renderer(BUILD/'libm6render.so',ASSET,'de_dust2',n,backend='optix') as r:
        env = StateArena(r,BUILD/'libm6sim.so')
        env.display = Display(r,WORK,mesh=True)
        snap = start(env,compile_bridge(),ds['init'][idx],6830+i)
        digest = hashlib.sha256(snap[0][:size].cpu().numpy().tobytes()).hexdigest()
        if digest!=ref['snapshots'][rank]:
            raise ValueError('unmatched snapshot')
        for label in labels(args):
            dest = folder/f'{label}_{rank}.pt'
            if dest.exists():
                continue
            name,mode = {'B_gruoff':('B','no_gru'),'B_inputoff':('B','no_prev'),
                         'A_off':('A','no_plan'),'B_off':('B','no_plan'),'G_off':('G','no_plan'),
                         'B_hold':('B','hold'),'B_slow':('B','slow_refresh')}.get(label,(label,None))
            if label.endswith('_cool'):
                name,mode = label.removesuffix('_cool'),'cool'
            net = build(name,base['net'])
            if name!='base':
                saved = load(root/name/f'step{args.until}.pt')
                assert saved['step']==args.until and saved['config']['name']==name
                net.load_state_dict(saved['net'])
                del saved
            net.max_groups = 40
            if mode:
                net.mode = mode
            runner = Solo(env,net.cuda().eval(),vision,hud)
            data = rollout(env,None,snap,Trial(plan=''),runner,None,ds['h'][idx],None,63000+i)
            write(dest,{k:v[:size].cpu() for k,v in data.items()})
            print('empty',rank,label,size,flush=True)
            del runner,net
            gc.collect()
            torch.cuda.empty_cache()


def report(root,args):
    folder = root/f'empty{args.until}'
    base = load(SOURCE/'test_control.pt')
    ref = base['human']
    cases = dict(human=dict(pose=ref[:,1:],keys=base['keys'],ticks=torch.full((len(ref),),1280)))
    for label in labels(args):
        parts = [load(folder/f'{label}_{rank}.pt') for rank in range(4)]
        cases[label] = {k:torch.cat([p[k] for p in parts]) for k in ('pose','keys','ticks')}
    with np.load(ROUTES) as source:
        library = source['chains'][source['counts']>=3]
    results,raw = {},{}
    for name,data in cases.items():
        pose = torch.cat((ref[:,:1],data['pose']),1)
        stats = measures(pose.numpy(),data['keys'].numpy(),data['ticks'].numpy(),ref.numpy(),library)
        raw[name] = stats
        results[name] = out = {k:float(v.mean()) for k,v in stats.items()}
        print(name,*[round(out[k],3) for k in ('cells','jammed','yaw_per_s','reverts','displacement')])
    ci = bootstrap([name[0] for name in base['names']])
    for name,stats in raw.items():
        results[name]['paired'] = {
            other:{key:ci(stats[key],raw[other][key])
                   for key in ('cells','shared_cells','reverts','efficiency','jammed','yaw_per_s','displacement')}
            for other in ('base','G','A','B','B_static','B_static_sim','B_limit_sim')
            if other in raw and other!=name}
    (folder/'navigation.json').write_text(json.dumps(results,indent=2,allow_nan=False))
