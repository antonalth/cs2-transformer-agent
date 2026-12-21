"""One independent PPO branch per GPU. Only write under the comparison folder."""
import argparse
import gc
import hashlib
import json
import os
import random
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from . import pro_ppo as p
from . import pro_duel_data as data
from .pro_duel_report import ROOT, OUT, CLIP
from .pro_combat import observer

ARMS = {'A':(), 'B':('human',), 'C':('bot',), 'D':('human','bot')}


def park_moments(opt):
    """Keep the planner's Adam moments in pinned RAM outside optimizer.step."""
    planner = next(g for g in opt.param_groups if g['name']=='planner')
    entries = [(opt.state[w],k) for w in planner['params'] if w in opt.state
               for k in ('exp_avg','exp_avg_sq')]
    cpu = [torch.empty_like(s[k],device='cpu',pin_memory=True) for s,k in entries]

    def park(*args):
        for (s,k),buf in zip(entries,cpu,strict=True):
            buf.copy_(s[k],non_blocking=True)
            s[k] = buf

    def unpark(*args):
        for s,k in entries:
            s[k] = s[k].cuda(non_blocking=True)

    park()
    opt.register_step_pre_hook(unpark)
    opt.register_step_post_hook(park)


def focused(net,source,ids):
    inputs,y,contact = data.batch(source,ids)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        pred = p.sensory(net,inputs,tile=32)[0][0].float()
    # Restrict bot supervision to camera and attack on selected visible targets.
    # Preserve the other controls, intention, and navigation targets from humans.
    keep = contact & (torch.arange(len(y),device=y.device)%CLIP>=8)
    delta = (pred[...,:2]-y[...,:2]).sum(1)
    per_tick = F.smooth_l1_loss(pred[...,:2],y[...,:2],beta=.25,reduction='none').sum(-1).mean(1)
    fire = F.binary_cross_entropy_with_logits(pred[...,13],y[...,9],reduction='none').mean(1)
    direct = (per_tick+.125*delta.abs().sum(-1)+.6*fire)[keep].mean()
    if source=='bot':
        return direct
    # Match the human camera path over 250 and 500 ms, within a single life.
    # The anchor's ordinary human action and plan loss stays present in PPO.
    drift = []
    for width in (4,8):
        mask = keep.view(-1,CLIP)[:,8:].unfold(1,width,width).any(-1)
        error = delta.view(-1,CLIP,2)[:,8:].unfold(1,width,width).sum(-1)
        drift.append(F.smooth_l1_loss(error[mask],torch.zeros_like(error[mask]),beta=1.))
    return direct+.12*sum(drift)


def extra_steps(learner,opt,arm,start,steps):
    sources = ARMS[arm]
    if not sources:
        return {}
    # Rehearse BETWEEN rollouts. There are no stale on-policy examples after a
    # supervised update. D uses the mean to give it the same total loss weight.
    for group in opt.param_groups:
        group['lr'] = .4*group['base']
    losses = []
    for step in range(start,start+steps):
        order = list(range(512))
        random.Random(data.SEED+step//128).shuffle(order)
        i = 4*(step%128)
        opt.zero_grad(set_to_none=True)
        stats = []
        for source in sources:
            loss = focused(learner.net,source,order[i:i+4])
            (loss/len(sources)).backward()
            stats.append(loss.detach())
        torch.nn.utils.clip_grad_norm_(learner.net.parameters(),.8,error_if_nonfinite=True)
        opt.step()
        losses.append(torch.stack(stats))
    opt.zero_grad(set_to_none=True)
    return dict(zip(sources,torch.stack(losses).mean(0).tolist()))


def histogram(smoke):
    path = OUT/'style.pt'
    if path.exists():
        return torch.load(path,weights_only=True,map_location='cuda')
    rows,_,_ = p.feed.manifest()
    hist = {}
    for j in range(4):
        h = p.demo_histograms(rows,j,smoke)
        for k,v in h.items():
            hist[k] = hist.get(k,0)+v
    return hist


@torch.no_grad()
def evaluate(learner,r,bank,front,root,smoke,*,split='eval'):
    net = learner.net.eval()
    standard = split=='standard'
    n = 2 if smoke else 8 if standard else 16
    env = p.worlds(r,bank,'ffa',n)
    eye = p.SharedCamera(env,net,front.vision)
    read = observer(env)
    try:
        for i in range(1 if smoke else 4 if standard else 2):
            seed = 696003+10*i if standard else 36520170+100*i
            path = root/f'{split}-{i}.npz'
            if split!='eval' and path.exists():
                continue
            rows = []
            def record(u,aux):
                world = read(env.ids().int().contiguous())
                world[:,1:1+env.participants,7] = env.match_totals[...,1]
                score,idx = aux[...,0].max(-1)
                point = net.image.centers[idx]+net.image.stride*aux.gather(
                    1,idx[:,None,None].expand(-1,1,4))[:,0,1:3]
                rows.append((world,u.clone(),torch.cat([point,score[:,None]],1)))
            trace,initial,_ = p.collect(env,eye,net,None,None,'ffa',seed,smoke,
                                       evaluate=True,sticky50=True,observer=record)
            truth,actions,det = (torch.stack(v,1).cpu().numpy() for v in zip(*rows,strict=True))
            t = trace[:,0].cpu().numpy()
            np.testing.assert_array_equal((truth[:,:,1:,2]>0).any(-1),t[...,7]>0)
            scores = env.match_totals[...,0].cpu().numpy()
            if standard:
                parent = json.loads((OUT/'parent.json').read_text())['step']
                with np.load(ROOT/f'benchmarks/step{parent}/sticky50/ffa-{i}.npz') as original:
                    np.testing.assert_array_equal(initial.cpu().numpy(),original['initial'])
                    assert seed==original['seed']
            with path.with_suffix('.tmp').open('wb') as f:
                np.savez_compressed(f,seed=seed,initial=initial.cpu().numpy(),trace=t,
                                    truth=truth,actions=actions,det=det,match_scores=scores,
                                    ids=env.ids().cpu().numpy())
            path.with_suffix('.tmp').replace(path)
            if split!='eval':
                print(split,seed,'kills',t[...,10].sum(),'deaths',t[...,11].sum(),flush=True)
            else:
                p.log(root,'eval',seed=seed,kills=float(t[...,10].sum()),deaths=float(t[...,11].sum()))
    finally:
        eye.close()
        if hasattr(net,'current'):
            del net.current


def standard_eval(args):
    """Replay the established development worlds against the original checkpoint."""
    root = OUT/args.run/'ABCD'[args.rank]
    saved = torch.load(root/'policy.pt',map_location='cpu',weights_only=True,mmap=True)
    parent = torch.load(OUT/'parent.pt',map_location='cpu',weights_only=True,mmap=True)
    assert saved['config']['sha256']==json.loads((OUT/'parent.json').read_text())['sha256']
    torch.manual_seed(saved['config']['seed'])
    learner = p.Learner(p.build(p.ARM,parent['identity']['seed']))
    learner.net.load_state_dict(saved['net'],strict=True)
    learner.cuda()
    del parent,saved
    front = p.feed.Frozen(batch=16)
    bank = p.feed.load_scenes()
    with p.feed.Renderer(p.feed.TEAM_BUILD/'libeval.so',p.feed.ASSET,'de_dust2',30,backend='optix') as r:
        for split in ('standard','recount'):
            evaluate(learner,r,bank,front,root,False,split=split)


def train(args):
    smoke = args.task=='smoke'
    arm = 'ABCD'[args.rank]
    root = OUT/args.run/arm
    root.mkdir(exist_ok=True,parents=True)
    source = ROOT/'latest.pt' if smoke else OUT/'parent.pt'
    if not smoke:
        meta = json.loads((OUT/'parent.json').read_text())
        with source.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=meta['sha256']:
                raise ValueError('parent changed')
    state = torch.load(source,map_location='cpu',weights_only=True,mmap=True)
    identity = state['identity']
    assert identity['movement']['kind']=='sticky50' and identity['rates']==p.RATES
    torch.manual_seed(data.SEED)
    learner = p.Learner(p.build(p.ARM,identity['seed']))
    learner.sticky50 = True
    learner.load_state_dict(state['model'],strict=True)
    learner.cuda()
    learner.tile = 32 if not args.dedicated else 128
    learner.anchor_tile = learner.tile
    opt = learner.optimizer()
    opt.load_state_dict(state['optimizer'])
    rate = state['rate']
    recent = {k:v.cuda() for k,v in state['recent'].items()}
    cfg = dict(parent=state['step'],sha256='smoke' if smoke else meta['sha256'],
               rollouts=args.rollouts,worlds=args.worlds,steps=args.steps,sources=ARMS[arm],
               seed=data.SEED,dedicated=args.dedicated)
    del state
    p.log(root,'start',**cfg)
    start = 0
    latest = root/'resume.pt'
    if not smoke and latest.exists():
        saved = torch.load(latest,map_location='cpu',mmap=True,weights_only=True)
        if saved['config']!=cfg:
            raise RuntimeError('resume configuration differs')
        learner.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        recent = {k:v.cuda() for k,v in saved['recent'].items()}
        rate,start = saved['rate'],saved['done']
        del saved
    if not args.dedicated:
        park_moments(opt)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    hist = histogram(smoke)
    front = p.feed.Frozen(batch=16)
    bank = p.feed.load_scenes()
    with p.feed.Renderer(p.feed.TEAM_BUILD/'libeval.so',p.feed.ASSET,'de_dust2',30,backend='optix') as r:
        env = p.worlds(r,bank,'ffa',2 if smoke else args.worlds)
        with torch.no_grad():
            eye = p.Camera(env,learner.net,front.vision)
        try:
            for i in range(start,1 if smoke else args.rollouts):
                began = time.monotonic()
                seed = 28206000+100*i
                trace,memory,batch = p.collect(env,eye,learner.net,learner.critic,None,'ffa',seed,smoke,
                                               sticky50=True,offload_rollout=not args.dedicated)
                stats = p.benchmark_stats(trace)
                digest = hashlib.sha256(trace.cpu().numpy().tobytes()).hexdigest()
                style,_ = p.adjustment(trace,hist,recent,.02,'ffa')
                anchor = data.anchor(i)
                rate,info = p.update(learner,opt,memory,trace,batch,style,anchor,'ffa',seed,rate,smoke)
                del trace,memory,batch,style,anchor
                loss = extra_steps(learner,opt,arm,i*args.steps,2 if smoke else args.steps)
                p.log(root,'rollout',index=i+1,seed=seed,trace=digest,stats=stats,
                      focused=loss,seconds=time.monotonic()-began,gb=torch.cuda.max_memory_reserved()/1e9,**info)
                if not smoke:
                    torch.cuda.synchronize()
                    p.store(latest,dict(config=cfg,done=i+1,rate=rate,recent=recent,
                            model=learner.state_dict(),optimizer=opt.state_dict()))
        finally:
            eye.close()
            del eye,env
            if hasattr(learner.net,'current'):
                del learner.net.current
        if not smoke:
            p.store(root/'policy.pt',dict(net=learner.net.state_dict(),config=cfg))
        del opt
        gc.collect()
        torch.cuda.empty_cache()
        evaluate(learner,r,bank,front,root,smoke)
        p.log(root,'complete',**cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task',choices=('prepare','train','smoke','histogram','standard'))
    parser.add_argument('rank',type=int,choices=range(4))
    parser.add_argument('--run',default='pilot')
    parser.add_argument('--rollouts',type=int,default=6)
    parser.add_argument('--worlds',type=int,default=8)
    parser.add_argument('--steps',type=int,default=24)
    parser.add_argument('--dedicated',action='store_true')
    args = parser.parse_args()
    if os.getenv('M7_SOUND')!='balanced' or os.getenv('M7_HRTF')!='steam' or os.getenv('M6_REPLAY')!='scoped-v5':
        parser.error('expected production stereo and replay settings')
    if not args.run.isidentifier() or not (1<=args.worlds<=30 and 1<=args.rollouts<=16 and 1<=args.steps<=128):
        parser.error('invalid experiment spec')
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(.80 if args.dedicated else .185)
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.task=='standard':
            standard_eval(args)
            return
        if args.task=='prepare':
            data.prepare(args.rank)
            return
        dist.init_process_group('nccl',init_method='file:///tmp/duel-group',world_size=1,rank=0,
                                device_id=torch.device('cuda',0))
        try:
            if args.task=='histogram':
                p.store(OUT/'style.pt',histogram(False))
            else:
                train(args)
        finally:
            dist.destroy_process_group()


if __name__=='__main__':
    main()
