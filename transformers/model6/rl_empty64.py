"""Model 6.4 in the same 208 empty-map starts as Model 6.3."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from .executor_data import ASSET, BUILD, WORK, Display, Renderer, read, write
from .executor_eval import compile_bridge, start
from .executor_report import bootstrap
from .rl_dm_routes import ROUTES
from .rl_single import restore
from .roam_eval import rollout, WARM
from .roam_live import Trial
from .roam_report import measures
from .single import SOURCE
from .single_live import Controller, Eyes
from .slow_report import load
from .teacher_loop import StateArena


class Solo:
    def __init__(self,actor,model,prefix,mode,sampling):
        self.actor,self.model,self.prefix = actor,model,prefix
        self.mode,self.sampling = mode,sampling

    def reset(self,seed):
        self.rng = torch.Generator(device='cuda').manual_seed(seed)
        self.base = Controller(self.actor,self.model,self.mode,prefix=self.prefix,sampling=self.sampling)

    def __call__(self,fresh):
        return self.base(self.actor.controls(),self.rng,fresh,self.actor.confidence)


@torch.no_grad()
def run(root,step,rank):
    torch.manual_seed(6319)
    torch.backends.cudnn.allow_tf32 = False
    saved = load(root/f'{step}.pt')
    fit = root.parent/saved['args']['fit']
    batch = 64
    ds = read(SOURCE,'test')
    i = batch*rank
    n = len(ds['names'])
    if not 3*batch<n<=4*batch:
        raise ValueError('expected four evaluation blocks')
    ids = torch.arange(i,i+batch,device='cuda').clamp_max(n-1)
    size = min(n-i,batch)
    prefix = ds['h'][ids,:WARM]
    ref = load(SOURCE/'test_control.pt')
    if ref['names']!=ds['names']:
        raise ValueError('demo order mismatch')
    bridge = compile_bridge()
    with Renderer(BUILD/'libm6render.so',ASSET,'de_dust2',batch,backend='optix') as r:
        env = StateArena(r,BUILD/'libm6sim.so')
        env.display = Display(r,WORK,mesh=True)
        env.check_state(6321)
        env.verify(6321)
        actor = Eyes(env)
        snapshot = start(env,bridge,ds['init'][ids],6830+i)
        digest = hashlib.sha256(snapshot[0][:size].cpu().numpy().tobytes()).hexdigest()
        if digest!=ref['snapshots'][rank]:
            raise ValueError('initial state mismatch')
        net = restore(root/f'{step}.pt')
        base = restore(fit/f"{saved['arm']}.pt")
        flat = restore(fit/'flat.pt')
        cases = dict(flat=flat,supervised=base,ppo=net,zero=net,shuffle=net,recent=net,both=net)
        rows = {}
        for case,model in cases.items():
            mode = case if case in ('shuffle','zero','recent') else 'own'
            sampling = 'both' if case=='both' else 'independent'
            solo = Solo(actor,model,prefix,mode,sampling)
            result = rollout(env,None,snapshot,Trial(plan=''),solo,None,prefix,None,63000+i)
            rows[case] = {k:v[:size].cpu() for k,v in result.items()}
            print('empty',rank,case,size,flush=True)
        write(root/f'empty{step}_{rank}.pt',dict(snapshot=digest,results=rows))


def report(root,step):
    base = load(SOURCE/'test_control.pt')
    ref = base['human']
    packs = [load(root/f'empty{step}_{r}.pt') for r in range(4)]
    if [p['snapshot'] for p in packs]!=base['snapshots']:
        raise ValueError('different snapshot hashes')
    results = dict(pro=dict(pose=ref[:,1:],keys=base['keys'],ticks=torch.full((len(ref),),1280)),
                   D=base['results']['D'],rank=load(SOURCE/'test_horizon.pt')['results']['rank'])
    for case in packs[0]['results']:
        results[case] = {k:torch.cat([p['results'][case][k] for p in packs]) for k in ('pose','ticks','keys')}
    with np.load(ROUTES) as source:
        library = source['chains'][source['counts']>=3]
    ci = bootstrap([v[0] for v in base['names']])
    raw,summary,pairs = {},{},{}
    for case,row in results.items():
        p = torch.cat((ref[:,:1],row['pose']),1)
        data = measures(p.numpy(),row['keys'].numpy(),row['ticks'].numpy(),ref.numpy(),library)
        raw[case] = data
        summary[case] = {k:float(v.mean()) for k,v in data.items()}
        print(case,'cells, shared, reversals, switches, efficiency, jammed, ADE',
              *[round(summary[case][k],3) for k in ('cells','shared_cells','reverts','switches','efficiency','jammed','ade')])
    for a in raw:
        for b in ('pro','rank','flat','supervised','ppo'):
            if a!=b:
                pairs[a+' - '+b] = {k:ci(v,raw[b][k]) for k,v in raw[a].items()}
    output = dict(starts=len(ref),summary=summary,paired=pairs,snapshots=base['snapshots'])
    (root/f'empty{step}.json').write_text(json.dumps(output,indent=2,allow_nan=False))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('step',type=int)
    p.add_argument('--report',action='store_true')
    args = p.parse_args()
    if not args.name.isidentifier() or args.step<1:
        p.error('invalid output or checkpoint step')
    path = Path('/out')/args.name
    if args.report:
        report(path,args.step)
    else:
        rank = int(os.environ['LOCAL_RANK'])
        torch.cuda.set_device(rank)
        with torch.cuda.stream(torch.cuda.Stream()):
            run(path,args.step,rank)
