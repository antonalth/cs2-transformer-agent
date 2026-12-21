"""One independent supervised initialization per GPU for the single executor."""
import argparse
import json
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from .executor_data import write
from .rl_single_cache import REFERENCE
from .single import ARMS, CHANNELS, Single, demo_data, demo_input, imitation, weights
from .slow_report import load


def teacher_data(cache):
    parts = [load(cache/f'teacher{i}_{rank}.pt') for i in range(3) for rank in range(4)]
    if {r['teacher'] for r in parts}!={REFERENCE} or len({r['seed'] for r in parts})!=len(parts):
        raise ValueError('incompatible teacher cache')
    # Hold out the last four lanes from every seed, including all of their lives.
    def split(ids):
        return tuple(torch.cat([p[k][ids] for p in parts]).cuda()
                     for k in ('h','local','fresh','target'))
    return split(slice(None,-4)),split(slice(-4,None))


def distill(output,truth):
    # D's camera has zero sampling variance. Imitate it directly, and match
    # the soft targets for every discrete button. Movement is drawn once.
    xy,a,b,f = output.split(CHANNELS,-1)
    target,left,walk,buttons = truth.split(CHANNELS,-1)
    cam = F.smooth_l1_loss(xy,target,beta=.12)
    def soft(logits,ref):
        return -(F.log_softmax(logits[:,:,0]/.7,-1)*F.softmax(ref[:,:,0]/.7,-1)).sum(-1).mean()
    axes = soft(a,left)+soft(b,walk)
    flags = F.binary_cross_entropy_with_logits(f/.7,(buttons/.7).sigmoid(),reduction='none')
    return 3*cam+axes+flags.mean()+flags[...,5:].sum(-1).mean()


@torch.no_grad()
def score(net,dev,teacher):
    net.eval()
    out = {}
    for mode in ('own','zero','shuffle') if net.arm!='flat' else ('own',):
        bc,dm = [],[]
        for h,a,near,far,valid in zip(*(x.split(16) for x in dev)):
            pred = net(h,demo_input(h),mode=mode)
            loss,aux = imitation(pred,a,near,far,valid)
            keys = torch.stack([x.argmax(-1) for x in pred[0].split(CHANNELS,-1)[1:3]],-1)
            bc.append(torch.stack([loss,aux,(keys==a[...,2:4]).all(-1).float().mean()])*len(h))
        for h,local,fresh,y in zip(*(x.split(16) for x in teacher)):
            p = net(h,local,fresh,mode)[0]
            xy = (p[...,:2]-y[...,:2]).abs().mean()
            dm.append(torch.stack([distill(p,y),xy])*len(h))
        row = torch.cat((sum(bc)/len(dev[0]),sum(dm)/len(teacher[0]))).tolist()
        out[mode] = dict(zip(('bc','aux','key_accuracy','teacher','mouse_mae'),row,strict=True))
    return out


def train(root,cache,arm,epochs):
    torch.manual_seed(6402)
    torch.set_float32_matmul_precision('high')
    net = Single(arm)
    net.initialize()
    net.cuda()
    data,series = demo_data('train')
    dev,held = demo_data('dev')
    if series&held:
        raise ValueError('overlapping series')
    teacher,probe = teacher_data(cache)
    opt = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01,fused=True)
    bs = 12
    start,step = time.monotonic(),0
    history = []
    best = float('inf')
    w,a = weights(arm)
    print('fitting',arm,len(data[0]),len(series),len(teacher[0]),flush=True)
    for epoch in range(1,epochs+1):
        net.train()
        for ids in torch.randperm(len(data[0]),device='cuda').split(bs):
            step += 1
            opt.param_groups[0]['lr'] = .001*min(1.,step/100.,.12+3*(1-step*bs/(len(data[0])*epochs)))
            h,y,near,far,valid = (x[ids] for x in data)
            # Shuffle teacher windows independently of the human examples.
            j = torch.randint(len(teacher[0]),(6,),device='cuda')
            t,local,fresh,goal = (x[j] for x in teacher)
            pred = net(h,demo_input(h))
            bc,aux = imitation(pred,y,near,far,valid)
            d = distill(net(t,local,fresh)[0],goal)
            loss = w*bc+a*aux+d
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        scores = score(net,dev,probe)
        own = scores['own']
        criterion = .5*own['bc']+own['teacher']
        row = dict(arm=arm,epoch=epoch,elapsed=time.monotonic()-start,step=step,dev=scores)
        history.append(row)
        print('FIT',json.dumps(row,allow_nan=False),flush=True)
        if criterion<best:
            best = criterion
            write(root/f'{arm}.pt',dict(net=net.state_dict(),arm=arm,epoch=epoch,dev=scores,
                  samples=len(data[0]),series=len(series),teacher=str(cache),updates=step))
        (root/f'{arm}.json').write_text(json.dumps(history,indent=2,allow_nan=False))
    del data
    test,test_ids = demo_data('test')
    if test_ids & (series|held):
        raise ValueError('overlapping test series')
    net.load_state_dict(load(root/f'{arm}.pt')['net'])
    result = score(net,test,probe)
    (root/f'{arm}_test.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print('TEST',arm,json.dumps(result),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--cache',default='single64_teacher')
    p.add_argument('--epochs',type=int,default=5)
    args = p.parse_args()
    if not args.name.isidentifier() or not args.cache.isidentifier() or args.epochs<1:
        p.error('invalid output or cache name or epoch count')
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    root = Path('/out')/args.name
    root.mkdir(exist_ok=True)
    if (root/f'{ARMS[rank]}.pt').exists():
        raise FileExistsError(root)
    train(root,root.parent/args.cache,ARMS[rank],args.epochs)
