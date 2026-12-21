"""Four independent Model 6.5 trials, with the same initial weights, data and seeds."""
import argparse
import json
import os
from pathlib import Path
import time

import torch

from .executor_data import write
from .slow_report import load
from .squad65 import ARMS, Squad, supervised

BASE = Path('/out/single64_run/6.pt')
FIELDS = ('features','pose','action','valid')


class Demos:
    def __init__(self, path, split):
        shards = [load(path/f'{split}{i}.pt') for i in range(4)]
        self.meta = sum((s['meta'] for s in shards),[])
        if len(set(map(tuple,self.meta)))!=len(self.meta):
            raise ValueError('duplicate example')
        self.series = {a[0] for a in self.meta}
        self.tensors = tuple(torch.cat([s[k].cuda() for s in shards]) for k in FIELDS)
        if any(len(x)!=len(self.meta) for x in self.tensors):
            raise ValueError('missing rows')
        self.n = len(self.meta)
        self.info = dict(split=split,clips=self.n,series=len(self.series),
                         demos=len({a[1] for a in self.meta}),decisions=int(self.tensors[-1].sum()))

    def __getitem__(self, idx):
        return tuple(v[idx] for v in self.tensors)


def policy(arm, source):
    checkpoint = load(source)
    if source==BASE:
        return Squad(arm, checkpoint['net']).cuda()
    if checkpoint['arm']!=arm:
        raise ValueError('wrong arm')
    net = Squad(arm)
    net.load_state_dict(checkpoint['net'])
    return net.cuda()


@torch.no_grad()
def evaluate(net,data,probes=True):
    net.eval()
    modes = {'own':{}}
    if probes:
        modes['shuffle'] = dict(shuffle=True)
        if net.connected:
            modes['alone'] = dict(comm=False)
    result = {}
    for mode,kwargs in modes.items():
        total = []
        for i in range(0,data.n,10):
            batch = data[i:i+10]
            total.append(torch.stack(supervised(net,batch,**kwargs))*batch[-1].sum())
        scores = (sum(total)/data.info['decisions']).tolist()
        result[mode] = dict(zip(('bc','aux','movement'),scores))
    return result


@torch.no_grad()
def old_examples():
    """Keep 6.4's response on prior simulator histories. Exclude all probe lanes."""
    from .rl_single import restore
    old = restore(BASE)
    paths = sorted(Path('/out/single64_teacher').glob('teacher*.pt'))
    if len(paths)!=12:
        raise ValueError('incomplete replay cache')
    features,fresh,reference = [],[],[]
    for path in paths:
        shard = load(path)
        h,x,f = (shard[k][:-4].cuda() for k in ('h','local','fresh'))
        features.append(torch.cat((h,x),-1))
        fresh.append(f)
        reference.append(old(h,x,f)[0])
    return tuple(torch.cat(t) for t in (features,fresh,reference))


def preserve(net,examples,rng):
    from .rl_single_fit import distill
    idx = torch.randint(len(examples[0]),(5,),device='cuda',generator=rng)
    x,f,goal = (part[idx] for part in examples)
    # These are unrelated solo perspectives. Never send them through team attention.
    p = net(x[:,None],torch.ones_like(f[:,None]),f[:,None],comm=False)[0][:,0]
    return distill(p,goal)


@torch.no_grad()
def matched_targets(train):
    """Run the starting policy on the same team frames used for human imitation."""
    from .rl_single import restore
    old = restore(BASE)
    rows = []
    for features in train.tensors[0].split(8):
        x = features.flatten(0,1)
        p = old(x[...,:512],x[...,512:].float())[0]
        rows.append(p.unflatten(0,(len(features),5)))
    return torch.cat(rows)


def fit(root,cache,arm,epochs,anchor=False,retain=0.,build=policy):
    from .rl_single_fit import distill
    net = build(arm,BASE)
    train,dev = Demos(cache,'train'),Demos(cache,'dev')
    if train.series & dev.series:
        raise ValueError('split leakage')
    print(arm,train.info,dev.info,flush=True)
    # Preserve the pre-trained executor while fitting the new message and auxiliary heads.
    rates = dict(exchange=.0006,merge=.0006,detail=.0006,adapter=.0004,
                 forecast=.001,slow=.00012,visual=.00002,spatial=.00001,body=.00002,action=.00001)
    rates.update(getattr(net,'rates',{}))
    opt = torch.optim.AdamW([dict(params=m.parameters(),peak=rates[name],lr=rates[name])
                            for name,m in net.named_children() if name in rates],weight_decay=.01,fused=True)
    rng = torch.Generator(device='cuda').manual_seed(6501)
    replay_rng = torch.Generator(device='cuda').manual_seed(7081)
    examples = old_examples() if anchor else None
    reference = matched_targets(train) if retain else None
    start = time.monotonic()
    history = []
    step,best = 0,float('inf')
    for epoch in range(1,epochs+1):
        net.train()
        train_stats = []
        for ids in torch.randperm(train.n,generator=rng,device='cuda').split(8):
            step += 1
            for group in opt.param_groups:
                group['lr'] = group['peak']*min(1.,step/60.,.15+3*(1-step/(((train.n+7)//8)*epochs)))
            batch = train[ids]
            bc,aux,acc,pred = supervised(net,batch,return_params=True)
            opt.zero_grad(set_to_none=True)
            loss = bc+.35*aux
            if retain:
                # distill expects batch/time/ticks/channels, masking out dead seats.
                good = batch[-1]
                loss = loss+retain*distill(pred[good][None],reference[ids][good][None])
            if anchor:
                loss = loss+preserve(net,examples,replay_rng)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            train_stats.append(torch.stack([bc,aux,acc]).detach())
        dev_result = evaluate(net,dev,False)['own']
        row = dict(arm=arm,epoch=epoch,elapsed=time.monotonic()-start,step=step,dev=dev_result,
                   train=torch.stack(train_stats).mean(0).tolist())
        history.append(row)
        print('FIT',json.dumps(row,allow_nan=False),flush=True)
        if dev_result['bc']<best:
            best = dev_result['bc']
            write(root/'bc.pt',dict(net=net.state_dict(),arm=arm,epoch=epoch,step=step,
                                      dev=dev_result,source=str(BASE),train=train.info,anchor=anchor,retain=retain))
        (root/'fit.json').write_text(json.dumps(history,indent=2,allow_nan=False))
    test = Demos(cache,'test')
    if test.series & (dev.series|train.series):
        raise ValueError('split leakage')
    selected = load(root/'bc.pt')
    net.load_state_dict(selected['net'])
    result = dict(arm=arm,epoch=selected['epoch'],test=test.info,**evaluate(net,test))
    print('HELD OUT',json.dumps(result,allow_nan=False),flush=True)
    (root/'test.json').write_text(json.dumps(result,indent=2,allow_nan=False))


def main(arms=ARMS,build=policy,configure=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['fit','play','ppo'])
    p.add_argument('name')
    p.add_argument('--cache',default='squad65data')
    p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--worlds',type=int,default=12)
    p.add_argument('--steps',type=int,default=6)
    p.add_argument('--label',default='bc')
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--alone',action='store_true')
    p.add_argument('--baseline',action='store_true')
    p.add_argument('--anchor',action='store_true')
    p.add_argument('--retain',type=float,default=0.)
    p.add_argument('--controls',action='store_true')
    p.add_argument('--blocks',type=int,default=1)
    p.add_argument('--seed',type=int,default=650101)
    args = p.parse_args()
    if not all(s.isidentifier() for s in (args.name,args.cache,args.label)) or min(
            args.epochs,args.steps,args.worlds,args.blocks)<1:
        p.error('invalid paths or limits')
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    torch.manual_seed(6500)
    torch.backends.cudnn.allow_tf32 = False
    arm = arms[rank]
    if configure is not None:
        arm = configure(args,arm,rank)
    root = Path('/out')/args.name/arm
    root.mkdir(exist_ok=True,parents=True)
    cache = Path('/out')/args.cache
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.stage=='fit':
            if (root/'bc.pt').exists():
                raise FileExistsError(root)
            torch.set_float32_matmul_precision('high')
            fit(root,cache,arm,args.epochs,args.anchor,args.retain,build)
        else:
            from .squad65_play import run
            run(args,root,cache,rank,build,Demos,arm)


if __name__=='__main__':
    main()
