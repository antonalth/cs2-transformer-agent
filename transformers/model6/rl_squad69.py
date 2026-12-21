"""One independent Model 6.9 experiment per GPU, with deterministic batch order."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import json
import os
import random
import time

import torch

from .executor_data import write
from .rl_squad69_data import ROOT,T
from .slow_report import load
from .squad69 import Model, ARMS, EXTRA, objective


def rows(split,source):
    out = []
    for rank in range(4):
        shard = load(ROOT/'data'/f'{split}_{source}_{rank}.pt')
        for i in range(len(shard['ticks'])):
            out.append({k:v[i] for k,v in shard.items()})
    return out


def pairs(steps,seed):
    h,n = [rows('train',source) for source in ('human','native')]
    rng = random.Random(seed)
    for i in range(steps):
        if i%len(h)==0:
            rng.shuffle(h)
        if i%len(n)==0:
            rng.shuffle(n)
        yield h[i%len(h)],n[i%len(n)]


def batches(iterator,skip_rgb=False):
    # Stage consecutive team clips in pinned host memory while the GPU optimizes.
    def prepare(pair):
        result = {}
        for k,v in pair[0].items():
            if k=='source':
                continue
            if k=='rgb' and skip_rgb:
                result[k] = torch.empty(2,5,T,0)
                continue
            buf = torch.empty((2,*v.shape),dtype=v.dtype,pin_memory=True)
            result[k] = torch.stack((v,pair[1][k]),out=buf)
        return result

    queue = deque()
    with ThreadPoolExecutor(1) as pool:
        while True:
            while len(queue)<3 and (pair:=next(iterator,None)) is not None:
                queue.append(pool.submit(prepare,pair))
            if not queue:
                return
            yield {k:v.cuda(non_blocking=True) for k,v in queue.popleft().result().items()}


def build(arm,seed):
    torch.manual_seed(seed)
    return Model(arm).cuda()


def train(args,root,arm):
    net = build(arm,args.seed)
    dest = root/arm
    dest.mkdir(exist_ok=False)
    groups = [dict(params=[p for p in net.parameters() if (p.ndim>1)==matrix],
                   weight_decay=.05 if matrix else 0.) for matrix in (True,False)]
    opt = torch.optim.AdamW(groups,lr=.0003,betas=(.9,.95),fused=True)
    stats = dict(arm=arm,seed=args.seed,steps=args.steps,params=sum(p.numel() for p in net.parameters()),
                 image=sum(p.numel() for p in net.image.parameters()))
    print('BUILD',stats,flush=True)
    (dest/'config.json').write_text(json.dumps(stats))
    clocks = []
    start = time.perf_counter()
    metrics = []
    count = torch.zeros(2,dtype=torch.long,device='cuda')
    log = (dest/'train.jsonl').open('x')
    for step,batch in enumerate(batches(pairs(args.steps,args.seed),arm=='A'),1):
        for g in opt.param_groups:
            g['lr'] = .0003*min(1.,step/min(100,args.steps*.1),.1+4.5*(1-step/args.steps))
        opt.zero_grad(set_to_none=True)
        a,b = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record()
        loss,values = objective(net,batch)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        b.record()
        count += batch['ticks'].gt(0).sum((1,2))
        metrics.append(torch.cat((values,norm[None])))
        clocks.append((a,b))
        if step==10 or step%100==0 or step==args.steps:
            avg = torch.stack(metrics).mean(0)
            if not torch.isfinite(avg).all():
                raise RuntimeError(f'nonfinite loss {avg}')
            elapsed = time.perf_counter()-start
            row = dict(step=step,arm=arm,seconds=round(elapsed,3),samples=count.tolist(),
                       fps=round(sum(count.tolist())/elapsed),ms=round(sum(x.elapsed_time(y) for x,y in clocks)/len(clocks),2),
                       peak_gb=round(torch.cuda.max_memory_allocated()/1e9,3),
                       **dict(zip(('loss','human','native','plan','spatial','grad'),avg.tolist())))
            print(json.dumps(row),file=log,flush=True)
            print('TRAIN',arm,step,row['fps'],row['ms'],[round(v,3) for v in avg.tolist()],flush=True)
            metrics.clear()
            clocks.clear()
        if step in (500,1000,args.steps):
            write(dest/f'{step}.pt',dict(net=net.state_dict(),arm=arm,step=step,seed=args.seed))
    log.close()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['train','probe','eval','bench','tracking','both'])
    parser.add_argument('name')
    parser.add_argument('--seed',type=int,default=6901)
    parser.add_argument('--steps',type=int,default=2000)
    parser.add_argument('--arms',nargs='+',default=list(ARMS),choices=ARMS+EXTRA)
    parser.add_argument('--worlds',type=int,default=24)
    parser.add_argument('--modes',nargs='+',default=['normal'],choices=[
        'normal','frame','no_dino','no_rgb','no_region','no_read','no_plan','no_flow'])
    args = parser.parse_args()
    if not args.name.isidentifier() or args.steps<=0 or args.worlds<=0:
        parser.error('expected a simple run name and positive training steps and worlds')
    if len(set(args.arms))!=len(args.arms):
        parser.error('each model must be assigned only once')
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    root = ROOT/args.name
    root.mkdir(exist_ok=True,parents=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        for arm in args.arms[rank::int(os.environ['LOCAL_WORLD_SIZE'])]:
            if args.stage=='train':
                train(args,root,arm)
            else:
                from .squad69_eval import run
                run(args,root,arm)
