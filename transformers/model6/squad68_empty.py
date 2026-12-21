"""Twenty seconds from the 208 archived Dust II starts with four unavailable teammates."""
import hashlib
import json

import numpy as np
import torch

from .dm_joint import RecordedDraw
from .dm_steering import Steering,SteeredDecoder
from .executor_data import ASSET, BUILD, WORK, Display, Renderer, read, write
from .executor_eval import compile_bridge,start
from .executor_report import bootstrap
from .rl_dm_routes import ROUTES
from .rl_single_cache import decoder
from .roam_eval import rollout
from .roam_live import Trial
from .roam_report import measures
from .single import SOURCE, CHANNELS
from .single_live import Eyes
from .slow_report import load
from .squad65_hud import TeamHUD
from .teacher_loop import StateArena


class Solo:
    def __init__(self,env,eye,hud,spec,net,probe):
        self.env,self.eye,self.hud = env,eye,hud
        self.net,self.probe = net,probe
        self.live = torch.zeros(env.n,5,dtype=torch.bool,device='cuda')
        self.live[:,0] = True
        self.ids = torch.zeros(env.n,dtype=torch.long,device='cuda')
        self.ctl = net.stream(net,env.n)
        self.base = self
        self.eye.rolling = spec.split('_')[0]!='reset'

    def reset(self,seed):
        self.rng = torch.Generator(device='cuda').manual_seed(seed)
        self.eye.begin()
        cfg = self.eye.cfg
        filt = Steering(**{k:cfg.steering[k] for k in ('smooth','gentle','damping')})
        self.decode = self.probe.configure(SteeredDecoder(filt,RecordedDraw(decoder(cfg)),self.eye.rgb,cfg.threshold))

    def __call__(self,fresh):
        # Only the HUD renderer sees the current pose.
        self.hud(self.eye.rgb,self.env.observe()[:,:90].reshape(-1,10,9),self.ids)
        h,x = self.eye.controls()
        feats = torch.cat((h,x.bfloat16()),-1)
        slots = torch.nn.functional.pad(feats[:,None],(0,0,0,4))
        p,_ = self.ctl(slots.flatten(0,1),self.live.flatten(),fresh.repeat_interleave(5))
        p = self.probe.predict(p[::5],feats,self.live[:,0],fresh)
        u = self.decode(p.split(CHANNELS,-1),self.rng,fresh,self.eye.confidence)
        self.probe.observe(p,u)
        return u


@torch.no_grad()
def run(root,arms,rank):
    from .rl_squad68 import Probe,reference
    ds = read(SOURCE,'test')
    n,i = 64,64*rank
    size = min(len(ds['names'])-i,n)
    idx = torch.arange(i,i+n,device='cuda').clamp_max(len(ds['names'])-1)
    ref = load(SOURCE/'test_control.pt')
    if ds['names']!=ref['names'] or size<=0:
        raise ValueError('unmatched solo starts')
    with Renderer(BUILD/'libm6render.so',ASSET,'de_dust2',n,backend='optix') as r:
        env = StateArena(r,BUILD/'libm6sim.so')
        env.display = Display(r,WORK,mesh=True)
        eye,hud = Eyes(env,rolling=True),TeamHUD('cuda')
        snap = start(env,compile_bridge(),ds['init'][idx],6830+i)
        digest = hashlib.sha256(snap[0][:size].cpu().numpy().tobytes()).hexdigest()
        if digest!=ref['snapshots'][rank]:
            raise RuntimeError('wrong simulator starting worlds')
        for spec in arms:
            path = root/f'{spec}_{rank}.pt'
            if path.exists():
                raise FileExistsError(path)
            name,*mods = spec.split('_')
            net = reference(name).cuda().eval()
            if 'noplan' in mods:
                act = net.act
                net.act = lambda x,z,age: act(x,torch.zeros_like(z),torch.zeros_like(age))
            runner = Solo(env,eye,hud,spec,net,Probe(mods,False,eye,net))
            data = rollout(env,None,snap,Trial(plan=''),runner,None,ds['h'][idx],None,63000+i)
            write(path,{k:v[:size].cpu() for k,v in data.items()})
            print('EMPTY',rank,spec,size,flush=True)


def report(root):
    base = load(SOURCE/'test_control.pt')
    ref = base['human']
    cases = dict(human=dict(pose=ref[:,1:],keys=base['keys'],ticks=torch.full((len(ref),),1280)))
    for path in sorted(root.glob('*_0.pt')):
        spec = path.stem[:-2]
        packs = [load(root/f'{spec}_{i}.pt') for i in range(4)]
        cases[spec] = {k:torch.cat([p[k] for p in packs]) for k in ('pose','ticks','keys')}
    with np.load(ROUTES) as source:
        library = source['chains'][source['counts']>=3]
    results,paths,stats_by_case = {},{},{}
    for case,data in cases.items():
        pose = torch.cat((ref[:,:1],data['pose']),1)
        if case in ('human','joint','joint_hold','final','bridge','half','adapt'):
            sample = pose[:,::8,[0,1,3]].clone()
            sample[...,:2] -= ref[:,:1,:2]
            paths[case] = sample.round().int().tolist()
        m = measures(pose.numpy(),data['keys'].numpy(),data['ticks'].numpy(),ref.numpy(),library)
        stats_by_case[case] = m
        results[case] = stats = {k:float(v.mean()) for k,v in m.items()}
        print(case,'cells, shared, reversals, efficiency, jam, yaw, displacement',
              *[round(stats[k],3) for k in ('cells','shared_cells','reverts','efficiency','jammed','yaw_per_s','displacement')])
    ci = bootstrap([name[0] for name in base['names']])
    for case,stats in stats_by_case.items():
        results[case]['paired'] = {
            other:{key:ci(stats[key],ref_stats[key])
                   for key in ('cells','shared_cells','reverts','efficiency','jammed','yaw_per_s','displacement')}
            for other,ref_stats in stats_by_case.items() if other in ('joint','final','bridge','half') and other!=case}
    (root/'navigation.json').write_text(json.dumps(results,indent=2,allow_nan=False))
    (root/'paths.json').write_text(json.dumps(paths,separators=(',',':'),allow_nan=False))
