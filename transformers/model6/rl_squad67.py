"""Shared four-rank 6.7 pretraining, then team deathmatch and persistent rounds."""
import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import time

import torch
from torch import nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from .executor_data import write
from .rl_single import restore
from .rl_squad65 import BASE
from .rl_squad67_cache import WAVES,partitions
from .rl_squad67_index import ROOT,INDEX
from .slow_report import load
from .squad67 import METRICS, TeamPolicy, imitation
from .squad67_data import WORLD,batches,order

SOURCE = Path('/out/squad66run/joint/ppo.pt')


def report(root,event,**fields):
    if dist.get_rank()==0:
        msg = json.dumps(dict(event=event,time=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                              **fields),allow_nan=False)
        print(msg,flush=True)
        with (root/'events.jsonl').open('a') as f:
            print(msg,file=f)


def optim(net):
    fresh = ('routes','choose','guide')
    groups = {}
    for key,p in net.named_parameters():
        m = key.split('.')[0]
        rate = .00035 if m in fresh else .00010 if m in ('planner','near','detail','slow') else .00004
        decay = .05 if p.ndim>=2 and 'status' not in key else 0.
        groups.setdefault((rate,decay),[]).append(p)
    return torch.optim.AdamW([dict(params=g,peak=lr,lr=lr,weight_decay=wd)
                             for (lr,wd),g in groups.items()],betas=(.9,.95),fused=True)


class BC(nn.Module):
    def __init__(self,net):
        super().__init__()
        self.net = net

    def forward(self,data,teacher):
        return imitation(self.net,data,teacher)


def stats(totals):
    dist.all_reduce(totals)
    values = (totals[:-1]/totals[-1].clamp_min(1)).tolist()
    return dict(zip(METRICS[:-1],values),frames=int(totals[-1]))


def accumulate(totals,metrics,count):
    totals[:-1] += metrics[:-1].double()*count
    totals[-1] += count


@torch.no_grad()
def validate(net,rows,rank,smoke):
    net.eval()
    totals = torch.zeros(len(METRICS),device='cuda',dtype=torch.float64)
    for batch,n,_ in batches(order(rows,6713,2 if smoke else 10),rank):
        _,out = imitation(net,batch)
        accumulate(totals,out,n)
    return stats(totals)


def train(args,index,root,rank,version):
    wave = args.wave
    waves = partitions(index['items'])
    rows = waves[wave]
    dev = [r for r in index['items'] if r['split']=='dev']
    plan = order(rows,6701+wave)
    total = sum(r['frames'] for group in waves for r in group)
    prev = sum(r['frames'] for group in waves[:wave] for r in group)
    if args.smoke:
        plan = sorted(plan,key=lambda b:-max(c[1]-c[0] for _,c in b))[:6]
    for r in rows+dev:
        if not (ROOT/(r['sha']+'.pt')).is_file():
            raise FileNotFoundError(r['sha'])
    final = root/f'wave{wave}.pt'
    latest = root/'latest.pt'
    if final.exists() or (wave==0 and latest.exists() and not args.resume):
        raise FileExistsError(root)
    net = TeamPolicy(load(SOURCE)['net']).cuda()
    teacher = restore(BASE).requires_grad_(False)
    opt = optim(net)
    first,seen,step = 0,prev,0
    if wave or args.resume:
        state = load(latest if args.resume else root/f'wave{wave-1}.pt')
        if state['index']!=version or state['wave']!=wave-int(not args.resume):
            raise ValueError('incompatible training state')
        net.load_state_dict(state['net'])
        opt.load_state_dict(state['optimizer'])
        step,seen = state['step'],state['seen']
        first = state['offset'] if args.resume else 0
        if seen!=prev+sum(c[-1] for group in plan[:first] for _,c in group):
            raise ValueError('checkpoint coverage mismatch')
    ddp = DDP(BC(net),device_ids=[rank],gradient_as_bucket_view=True)
    def save(path,offset):
        if rank==0:
            write(path,dict(net=net.state_dict(),optimizer=opt.state_dict(),wave=wave,step=step,offset=offset,
                            index=version,seen=seen,total=total,source=str(SOURCE),rolling=True))
    report(root,'bc_start',wave=wave,demos=len(rows),updates=len(plan),seen=seen,total=total,
           parameters=sum(p.numel() for p in net.parameters()),offset=first)
    totals = torch.zeros(len(METRICS),device='cuda',dtype=torch.float64)
    start = time.monotonic()
    t0 = seen
    ddp.train()
    for i,(batch,n,global_n) in enumerate(batches(plan[first:],rank),first+1):
        step += 1
        factor = min(1.,step/300.,.10+.9*(total-seen)/(.10*total))
        for group in opt.param_groups:
            group['lr'] = factor*group['peak']
        opt.zero_grad(set_to_none=True)
        loss,values = ddp(batch,teacher)
        (loss*(WORLD*n/global_n)).backward()
        norm = nn.utils.clip_grad_norm_(ddp.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        seen += global_n
        accumulate(totals,values,n)
        if i%100==0 or i in (1,len(plan)):
            row = stats(totals)
            seconds = time.monotonic()-start
            report(root,'bc_train',wave=wave,offset=i,step=step,seen=seen,scale=factor,norm=float(norm),
                   fps=round((seen-t0)/seconds),peak_gb=torch.cuda.max_memory_allocated()/1e9,**row)
            totals.zero_()
        if i%300==0:
            save(latest,i)
    if not args.smoke and seen!=prev+sum(r['frames'] for r in rows):
        raise ValueError('incomplete wave')
    score = validate(net,dev,rank,args.smoke)
    save(latest,len(plan))
    save(final,len(plan))
    report(root,'bc_done',wave=wave,step=step,seen=seen,total=total,dev=score,seconds=time.monotonic()-start)
    dist.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('bc','rl'))
    parser.add_argument('name')
    parser.add_argument('--wave',type=int,choices=range(WAVES),default=0)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--dm',type=int,default=32)
    parser.add_argument('--rounds',type=int,default=24)
    parser.add_argument('--worlds',type=int,default=12)
    args = parser.parse_args()
    if not args.name.isidentifier() or min(args.dm,args.rounds,args.worlds)<1 or args.worlds%3:
        parser.error('invalid run or batch configuration')
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    torch.manual_seed(6701)
    raw = (ROOT/'index.json').read_bytes()
    version = hashlib.sha256(raw).hexdigest()
    index = json.loads(raw)
    if index['digest']!=hashlib.sha256(INDEX.read_bytes()).hexdigest():
        raise ValueError('seven-map index changed')
    root = Path('/out')/args.name
    root.mkdir(exist_ok=True,parents=True)
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank),timeout=timedelta(minutes=15))
    try:
        if dist.get_world_size()!=WORLD:
            raise RuntimeError('expected four ranks')
        with torch.cuda.stream(torch.cuda.Stream()):
            if args.stage=='bc':
                torch.set_float32_matmul_precision('high')
                train(args,index,root,rank,version)
            else:
                from .squad67_rl import train_rl
                train_rl(args,index,root,rank,version,report)
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    main()
