"""Offline deathmatch evaluation and distributed PPO of a single planner-conditioned executor."""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from .dm_transfer import Transfer
from .executor_data import write
from .rl_dm_cache import environment
from .rl_encounters import evaluate
from .rl_pilot import ASSET, Renderer
from .rl_suite import digest
from .rl_single_cache import REFERENCE
from .round_policy import checkpoint_path
from .route_dm import SEEDS, WORLDS
from .single import ARMS, Single, demo_data
from .single_live import Controller, Eyes
from .single_ppo import Joint, optimizer, update
from .slow_report import load
from .team_env import TEAM_BUILD


def restore(path,device='cuda'):
    saved = load(path)
    net = Single(saved['arm'])
    net.load_state_dict(saved['net'])
    return net.to(device).eval()


def sample(env,actor,net,root,rank,tag,mode='own',step=0,sampling='independent'):
    path = root/('train' if step else 'matches_'+tag)
    if rank==0:
        path.mkdir(exist_ok=bool(step))
    dist.barrier()
    seed = (1642000+step*4+rank) if step else SEEDS[rank]
    ctl = Controller(actor,net,mode,train=bool(step),sampling=sampling)
    profile = Transfer(env,1+seed%4,4,seed,'both')
    stats = evaluate(env,actor,seed,path,str(seed),trace=True,camera_trace=True,
                     steering=ctl,transfer=profile)
    info = {k:stats[k] for k in ('seed','kills','deaths','sightings','rendered_fps')}
    reports = [None]*4
    dist.all_gather_object(reports,info)
    if rank==0:
        if not step:
            (path/'progress.json').write_text(json.dumps(reports,indent=2))
        print('MATCH',tag,step,{k:sum(r[k] for r in reports) for k in ('kills','deaths','sightings')},flush=True)
    return ctl,profile,path/f'{seed}.npz',reports


def train(args,rank,root,actor,env):
    source = root.parent/args.fit/f'{args.arms[0]}.pt'
    net = restore(source)
    ddp = DDP(Joint(net),device_ids=[rank],broadcast_buffers=False)
    opt = optimizer(net)
    data,_ = demo_data('train',rank)
    sources = {str(p):digest(p) for p in (source,checkpoint_path(REFERENCE))}
    history = []
    start = time.monotonic()
    for step in range(1,args.steps+1):
        ctl,profile,path,reports = sample(env,actor,net,root,rank,net.arm,step=step)
        details = update(ddp,opt,ctl,profile,path,data,step)
        if rank==0:
            row = dict(step=step,decisions=step*4*WORLDS*960,rank=reports,
                       elapsed=time.monotonic()-start,**details)
            history.append(row)
            write(root/f'{step}.pt',dict(net=net.state_dict(),arm=net.arm,history=history,
                  optimizer=opt.state_dict(),sources=sources,args=vars(args)))
            print('PPO',json.dumps(row,allow_nan=False),flush=True)
            (root/'progress.json').write_text(json.dumps(history,indent=2,allow_nan=False))
        dist.barrier()
        if step==args.steps or step in args.evaluate:
            sample(env,actor,net,root,rank,f'ppo{step}')
    for mode in args.controls:
        sample(env,actor,net,root,rank,f'ppo{args.steps}_{mode}',mode)


def run(args,rank):
    root = Path('/out')/args.name
    if rank==0 and not args.sampling:
        root.mkdir()
    dist.barrier()
    torch.manual_seed(6403)
    if args.steps or args.sampling:
        # Match the recurrent cell math in online and batched cuDNN GRU calls.
        torch.backends.cudnn.allow_tf32 = False
    with Renderer(TEAM_BUILD/'libeval.so',ASSET,'de_dust2',WORLDS,backend='optix') as r:
        env = environment(r,WORLDS,True,12,True,'normal')
        actor = Eyes(env)
        if args.sampling:
            ck = load(root/f'{args.resume}.pt')
            net = restore(root/f'{args.resume}.pt')
            if ck['history'][-1]['step']!=args.resume:
                raise ValueError('incorrect checkpoint')
            for kind in args.sampling:
                sample(env,actor,net,root,rank,f'ppo{args.resume}_{kind}',sampling=kind)
            return
        if args.steps:
            return train(args,rank,root,actor,env)
        for arm in args.arms:
            net = restore(root.parent/args.fit/f'{arm}.pt')
            sample(env,actor,net,root,rank,arm)
            for mode in args.controls:
                sample(env,actor,net,root,rank,arm+'_'+mode,mode)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--fit',default='single64_fit')
    p.add_argument('--arms',choices=ARMS,nargs='+',default=ARMS)
    p.add_argument('--steps',type=int,default=0)
    p.add_argument('--evaluate',type=int,nargs='*',default=[3])
    p.add_argument('--controls',nargs='*',choices=('zero','shuffle','recent'),default=[])
    p.add_argument('--sampling',nargs='+',choices=('shared','damped','both'))
    p.add_argument('--resume',type=int,help='existing step for a sampling-only comparison')
    args = p.parse_args()
    if bool(args.sampling)!=(args.resume is not None) or (args.sampling and (args.steps or args.controls)):
        p.error('supply --resume and --sampling together for inference only')
    if args.steps<0 or (args.steps and (len(args.arms)!=1 or args.arms[0]=='flat')):
        p.error('supply exactly one planner arm for joint PPO')
    if not args.name.isidentifier() or not args.fit.isidentifier():
        p.error('supply fresh output name and valid fit directory')
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl',timeout=timedelta(minutes=4),device_id=torch.device('cuda',rank))
    try:
        if dist.get_world_size()!=4 or dist.get_rank()!=rank:
            raise RuntimeError('expected one local process per GPU')
        with torch.cuda.stream(torch.cuda.Stream()):
            run(args,rank)
    finally:
        dist.destroy_process_group()
