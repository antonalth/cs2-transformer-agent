"""Paired PPO evaluations. All match starts and human development clips are fixed."""
from collections import defaultdict
from functools import partial
import gc
import json
import math
import time

import numpy as np
import torch
import torch.distributed as dist

from . import quick_team as qt
from .quick_play import SharedCamera
from .pro_temperature_report import metrics,paired,per_world
from .squad69_ppo import worlds
from .team_study import SPLITS
from .team_study_full import sensory
from .team_study_run import batches


def component(name):
    if name.startswith('body.4.'):
        return 'action_output'
    if name.startswith('v7.aux.'):
        return 'plan_forecast'
    module=name.partition('.')[0]
    groups={
        'vision':('image','sem','fuse','local','mix','score'),
        'audio':('audio','sound'),
        'temporal_trunk':('trunk',),
        'enemy_detector':('detect',),
        'planner_input':('observation',),
        'planner':('planner',),
        'plan_decoder':('intent','v7'),
        'executor':('state','body'),
        'direct_attention':('query','vkv','akv','position','age','where','empty'),
    }
    return next((k for k,members in groups.items() if module in members),module)


class Displacement:
    """Reference is captured on CPU before loading any PPO resume state."""
    def __init__(self,learner):
        self.base={k:p.detach().to('cpu',copy=True) for k,p in learner.named_parameters()
                   if p.requires_grad}

    @torch.no_grad()
    def measure(self,learner):
        # Aggregate squared norms first. The critic has its own initialization.
        groups=defaultdict(lambda:[0,0.,0.])
        for name,p in learner.named_parameters():
            if name not in self.base:
                continue
            start=self.base[name]
            delta=p.detach().cpu()-start
            size=torch.linalg.vector_norm(start,dtype=torch.float64).item()**2
            change=torch.linalg.vector_norm(delta,dtype=torch.float64).item()**2
            keys=('critic',) if name.startswith('critic.') else (
                'policy',component(name.removeprefix('net.')))
            for key in keys:
                values=groups[key]
                values[0]+=p.numel()
                values[1]+=size
                values[2]+=change
        return {key:dict(parameters=n,initial_norm=math.sqrt(x),change_norm=math.sqrt(d),
                         relative_pct=100*math.sqrt(d/x) if x else None)
                for key,(n,x,d) in groups.items()}


def modes(seen,smoke,boundary):
    million=seen//1_000_000
    if smoke or boundary or million==1 or million%5==0:
        return ('ffa','tdm','full','late')
    return ('ffa','tdm') if million>=20 else ('ffa',)


def replay_scores(net,data,tile):
    # Keep both complete temporal streams. Run their spatial encoders in tiles,
    # just as in PPO replay, instead of materializing 640 images of CNN activations.
    outputs=[]
    for i,live in enumerate(data['live']):
        idx=torch.where(live.flatten())[0]
        def part(key):
            return data[key][i*live.numel():(i+1)*live.numel()][idx]
        fresh=data['fresh'][i]
        packed=(part('rgb'),part('patches'),part('motion'),fresh.flatten()[idx],
                idx,part('pcm'),live,fresh)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            outputs.append(sensory(net,packed,tile=tile))
    (p,z,_),(bot,bz,aux)=outputs
    valid=torch.arange(4,device=p.device)<data['ticks'][0,...,None]
    action=qt.imitation(p,data['action'][0],valid)[0]
    plan=net.losses(z.float(),None,data['pose'][:1])[0]
    scores=qt.errors(net,data,torch.stack((p,bot)),torch.cat((z,bz)),aux)
    return scores,action,plan


@torch.no_grad()
def retention(net,rank,smoke):
    # Same 96 windows as the BC development benchmark. Reduce counts across
    # ranks so that estimates weight valid ticks equally, including short lives.
    count=dist.get_world_size() if smoke else math.prod(SPLITS['dev'])
    order=range(rank,count,dist.get_world_size())
    sums=None
    for data in batches('dev',order):
        metrics,action,plan=replay_scores(net,data,16 if smoke else 128)
        rows=[metrics[k] for k in metrics if k.startswith('human_') or k=='bot_hit8']
        values=torch.stack(rows+[torch.stack((loss,loss.new_ones(()))) for loss in (action,plan)])
        sums=values.double() if sums is None else sums+values
    dist.all_reduce(sums)
    keys=[k for k in metrics if k.startswith('human_') or k=='bot_hit8']
    keys+=['human_action_loss','human_plan_loss']
    return dict(clips=count,**dict(zip(keys,(sums[:,0]/sums[:,1].clamp_min(1)).tolist(),strict=True)))


def match_counts(trace,mode,scores=None,ids=None):
    live=trace[...,12]>0
    pair=live[...,1:] & live[...,:-1] & (trace[...,1:,17]==0)
    diff=trace[...,:5].diff(dim=2)
    speed=diff[...,:2].norm(dim=-1)
    angle=((diff[...,3:5]+180)%360-180).norm(dim=-1)
    k,d=(trace[...,j].sum((1,2)) for j in (10,11))
    out=dict(worlds=k.new_tensor(len(k)),kills=k.sum(),deaths=d.sum(),damage=trace[...,8].sum(),
             ticks=trace[...,12].sum(),pairs=pair.sum(),distance=speed[pair].sum(),
             stopped=(speed[pair]<1).sum(),camera=angle[pair].sum(),snaps=(angle[pair]>20).sum(),
             seats=live.any(2).sum(),sightings=((trace[...,7]>0)&live).any(2).sum())
    if mode=='ffa':
        me=scores.gather(1,ids)
        ahead=(scores>me).sum(1)
        ties=(scores==me).sum(1)
        out.update(first=((ahead==0)&(ties==1)).sum(),rank=(1+ahead+.5*(ties-1)).sum())
    elif mode=='tdm':
        out.update(wins=(k>d).sum())
    else:
        wins=trace[:,0,:,14].sum(1)>0
        out.update(wins=wins.sum(),clock_wins=(wins&(trace[:,0,:,15].sum(1)==4)).sum())
    return out


def summarize(counts):
    c=dict(counts)
    minutes=c.pop('ticks')/3840
    pairs=max(1,c.pop('pairs'))
    c.update(kd=c['kills']/max(1,c['deaths']),kills_min=c['kills']/max(minutes,1e-8),
             damage_min=c['damage']/max(minutes,1e-8),stopped_pct=100*c.pop('stopped')/pairs,
             speed=16*c.pop('distance')/pairs,camera_deg_s=16*c.pop('camera')/pairs,
             snaps_min=960*c.pop('snaps')/pairs)
    if 'rank' in c:
        c['mean_rank']=c.pop('rank')/c['worlds']
    return c


def record_match(folder,mode,rank,seed,trace,initial,extra):
    path=folder.parent/f'start-{mode}-{rank}.npy'
    if path.exists():
        np.testing.assert_array_equal(np.load(path,allow_pickle=False),initial)
    else:
        with path.with_suffix('.partial').open('wb') as f:
            np.save(f,initial,allow_pickle=False)
        path.with_suffix('.partial').replace(path)
    path=folder/f'{mode}-{rank}.npz'
    with path.with_suffix('.partial').open('wb') as f:
        np.savez_compressed(f,seed=seed,trace=trace,initial=initial,**extra)
    path.with_suffix('.partial').replace(path)


@torch.no_grad()
def match(renderer,bank,vision,hud,net,rank,mode,smoke,folder,collect,*,local=False,confirm=False):
    # The same seeds and team sizes as the pretraining development matches.
    solo=mode=='ffa'
    seed=696003+10*rank if solo else 19380000+100*(105+rank)
    n=2 if smoke else 8 if solo else 6
    if confirm:
        if not (local and solo and not smoke):
            raise ValueError('extra FFA starts are for separate evaluations only')
        n=16
        seed=20301600+100*rank
    env=worlds(renderer,bank,'round' if mode in ('full','late') else mode,n)
    eye=SharedCamera(env,net,vision)
    try:
        trace,initial,_=collect(env,eye,net,None,hud,mode,seed,smoke,evaluate=True)
        extra={}
        if solo:
            extra=dict(scores=env.match_totals[...,0],ids=env.ids())
        counts=match_counts(trace,mode,**extra)
        record_match(folder,mode,rank,seed,trace.cpu().numpy(),initial.cpu().numpy(),
                     {k:x.cpu().numpy() for k,x in extra.items()})
        values=torch.stack(list(counts.values())).double()
        if not local:
            dist.all_reduce(values)
        return summarize(dict(zip(counts,values.tolist(),strict=True)))
    finally:
        eye.close()
        if hasattr(net,'current'):
            del net.current


def paired_matches(folder,mode,ranks,*,other=None):
    """Pool within matches and compare matched starts, even for variable round lengths."""
    if other is None:
        other=folder/'sticky50'
    groups=[[],[]]
    for rank in range(ranks):
        file=f'{mode}-{rank}.npz'
        with np.load(folder/file) as a, np.load(other/file) as b:
            for key in ('initial','seed'):
                np.testing.assert_array_equal(a[key],b[key])
            for group,data in zip(groups,(a,b)):
                trace=data['trace']
                if trace.shape[2]<65:
                    trace=np.pad(trace,((0,0),(0,0),(0,65-trace.shape[2]),(0,0)))
                group.append(per_world(trace))
    cold,sticky=({key:np.concatenate([r[key] for r in rows]) for key in rows[0]}
                 for rows in groups)
    return metrics(cold),metrics(sticky),paired(sticky,cold)


@torch.no_grad()
def benchmark(root,step,counts,boundary,smoke,learner,drift,renderer,bank,vision,hud,collect,report):
    rank=dist.get_rank()
    seen=sum(sum(c.values()) for c in counts)
    folder=root/'benchmarks'/f'step{step}'
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/'summary.json'
    dual=learner.sticky50
    # A validated summary is written last. An interrupted benchmark is replayed.
    done=torch.tensor(int(rank==0 and path.exists()),device='cuda')
    dist.broadcast(done,src=0)
    if done.item():
        saved=json.loads(path.read_text())
        if (saved['step']!=step or saved['counts']!=counts or
                dual!=('sticky50_matches' in saved) or
                dual and saved['sticky50_matches'].keys()!=saved['matches'].keys()):
            raise RuntimeError('benchmark cursor changed')
        return
    start=time.monotonic()
    net=learner.net.eval()
    weights=drift.measure(learner) if rank==0 else None
    dev=retention(net,rank,smoke)
    games,sticky={},{}
    if dual:
        (folder/'sticky50').mkdir(exist_ok=True)
    for mode in modes(seen,smoke,boundary):
        games[mode]=match(renderer,bank,vision,hud,net,rank,mode,smoke,folder,collect)
        gc.collect()
        torch.cuda.empty_cache()
        if dual:
            sticky[mode]=match(renderer,bank,vision,hud,net,rank,mode,smoke,
                               folder/'sticky50',partial(collect,sticky50=True))
            gc.collect()
            torch.cuda.empty_cache()
    if rank==0:
        data=dict(step=step,seen=seen,counts=counts,smoke=smoke,weights=weights,
                  dev=dev,matches=games,seconds=time.monotonic()-start)
        if dual:
            intervals={}
            for mode in games:
                a,b,intervals[mode]=paired_matches(folder,mode,dist.get_world_size())
                games[mode].update(a)
                sticky[mode].update(b)
            data.update(training_sampler='sticky50',sticky50_matches=sticky,
                        sticky50_minus_independent_95=intervals)
        tmp=path.with_suffix('.partial')
        tmp.write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')
        tmp.replace(path)
        report('ppo_benchmark',**data)
    dist.barrier()
