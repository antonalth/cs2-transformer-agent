"""One DDP policy. Alternate data seeds across ranks, keep the same evaluation starts."""
import random
import time

import numpy as np
import torch
from torch import nn
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from .executor_data import write
from .rl_coord import clipped
from .rl_pilot import ASSET, Renderer
from .rl_squad67_cache import WAVES,partitions
from .round_env import load_scenes
from .single_live import Eyes
from .single_ppo import ratios
from .slow_report import load
from .squad65 import mean
from .squad65_hud import TeamHUD
from .squad65_play import play
from .squad65_ppo import returns
from .squad67 import TeamPolicy,imitation
from .squad67_data import Reader,WORLD
from .team_env import TEAM_BUILD, TeamWorlds


class Update(nn.Module):
    def __init__(self,net):
        super().__init__()
        self.net = net

    def forward(self,batch,ticks,adv,target,demo):
        x,live,fresh,old,value,sample = batch
        p,v,_ = self.net(x,live,fresh)
        use = torch.arange(4,device=x.device)<ticks[...,None]
        change,distances = ratios(p,old,sample,use)
        pol = clipped(change,adv,live)
        personal = F.smooth_l1_loss(v[...,0],target[...,0],reduction='none')
        pooled = (v[...,1]*live).sum(1)/live.sum(1).clamp_min(1)
        shared = F.smooth_l1_loss(pooled,target[:,0,:,1],reduction='none')
        critic = mean(personal,live)+mean(shared,live.any(1))
        bc,_ = imitation(self.net,demo)
        loss = pol+.3*critic+.08*bc
        with torch.no_grad():
            metrics = torch.stack((mean(distances,live),pol,critic,bc))
            err = torch.stack(((p-old).abs().max(),(v-value).abs().max(),
                               change.abs().max(),distances.max()))
        return loss,metrics,err


def update(ddp,opt,buf,trace,demo_fn,step,rank):
    ddp.train()
    ticks = trace[...,12]
    if not torch.equal(ticks>0,buf[1]):
        raise RuntimeError('action ownership mismatch')
    target,adv = returns(trace,buf[4])
    rng = torch.Generator(device='cuda').manual_seed(670000+step*WORLD+rank)
    stats = []
    for _ in range(3):
        for ids in torch.randperm(len(trace),generator=rng,device='cuda').split(3):
            batch = tuple(t[ids] for t in buf)
            opt.zero_grad(set_to_none=True)
            loss,metrics,err = ddp(batch,ticks[ids],adv[ids],target[ids],demo_fn())
            loss.backward()
            nn.utils.clip_grad_norm_(ddp.parameters(),.8,error_if_nonfinite=True)
            if not stats:
                dist.all_reduce(err,op=dist.ReduceOp.MAX)
                if not torch.isfinite(err).all() or (err>err.new_tensor([.003,.003,.003,.0001])).any():
                    raise RuntimeError(f'online to replay disagreement {err.tolist()}')
                replay = err.tolist()
            dist.all_reduce(metrics,op=dist.ReduceOp.AVG)
            if not torch.isfinite(metrics).all():
                raise RuntimeError('nonfinite optimizer metrics')
            if metrics[0]>.025:
                break
            opt.step()
            stats.append(metrics)
        if metrics[0]>.025:
            break
    if not stats:
        raise RuntimeError('no accepted updates')
    return dict(updates=len(stats),replay=replay,stop_kl=metrics[0].item(),
                **dict(zip(('kl','policy','critic','imitation'),torch.stack(stats).mean(0).tolist())))


def summary(trace,dm):
    k,d = trace[...,10].sum((1,2)),trace[...,11].sum((1,2))
    wins = (k>d) if dm else (trace[:,0,:,14].sum(1)>0)
    live = trace[...,12]>0
    pair = live[:,:,:-1] & live[:,:,1:] & (trace[:,:,1:,17]==0)
    stopped = (trace[:,:,1:,:2]-trace[:,:,:-1,:2]).norm(dim=-1)<1.
    counts = torch.stack((k.sum(),d.sum(),wins.sum(),live.sum(),(stopped & pair).sum(),pair.sum()))
    dist.all_reduce(counts)
    k,d,w,n,h,p = counts.long().tolist()
    return dict(kills=k,deaths=d,kd=k/max(d,1),wins=w,worlds=len(trace)*WORLD,
                decisions=n,stopped_pct=100*h/max(p,1))


def train_rl(args,index,root,rank,version,report):
    last = 0 if args.smoke else WAVES-1
    bc = load(root/f'wave{last}.pt')
    if bc['index']!=version or (not args.smoke and bc['seen']!=bc['total']):
        raise RuntimeError('RL needs the complete matching supervised pass')
    net = TeamPolicy().cuda()
    net.load_state_dict(bc['net'])
    rates = dict(value=.0005,planner=.000008,slow=.000008,near=.000008,
                 choose=.000006,routes=.000006,guide=.000008)
    opt = torch.optim.AdamW([dict(params=m.parameters(),lr=rates.get(k,.000003))
                             for k,m in net.named_children()],weight_decay=.01)
    first,decisions = 0,0
    latest = root/'rl_latest.pt'
    if args.resume:
        state = load(latest)
        if state['index']!=version or state['schedule']!=(args.dm,args.rounds,args.worlds):
            raise RuntimeError('incompatible RL schedule')
        net.load_state_dict(state['net'])
        opt.load_state_dict(state['optimizer'])
        first,decisions = state['step'],state['decisions']
    elif latest.exists():
        raise FileExistsError(latest)
    ddp = DDP(Update(net),device_ids=[rank],gradient_as_bucket_view=True)
    reader = Reader()
    train = partitions(index['items'])[0] if args.smoke else index['items']
    options = [(r['sha'],c) for r in train if r['split']=='train' and r['map']=='de_dust2'
               for c in r['clips'] if c[-1]>=32]
    report(root,'rl_start',step=first,bc_seen=bc['seen'],dm=args.dm,rounds=args.rounds,worlds=args.worlds*WORLD)
    bank = load_scenes()
    with Renderer(TEAM_BUILD/'libeval.so',ASSET,'de_dust2',args.worlds*5,backend='optix') as r:
        dm = TeamWorlds(r,bank,args.worlds,dm=True,seats=5,spacing=800,reaction=12,inplace=True)
        rd = TeamWorlds(r,bank,args.worlds,dm=False,seats=5,inplace=True)
        eye,hud = Eyes(dm,rolling=True),TeamHUD('cuda')

        def evaluate(stage):
            for i,kind in enumerate(('dm','late','full')):
                seed = 679000+rank*10+i
                trace,start,_,_ = play(dm if i==0 else rd,eye,hud,net,kind,seed,smoke=args.smoke)
                if stage!='bc':
                    with np.load(root/f'bc_{kind}_{rank}.npz') as source:
                        np.testing.assert_array_equal(source['start'],start.cpu().numpy())
                np.savez_compressed(root/f'{stage}_{kind}_{rank}.npz',start=start.cpu().numpy(),
                                    trace=trace.cpu().numpy(),seed=seed)
                report(root,'eval',stage=stage,kind=kind,**summary(trace,i==0))

        if first==0:
            evaluate('bc')
        for step in range(first,args.dm+args.rounds):
            kind = 'dm' if step<args.dm else 'mixed'
            rng = random.Random(679400+step*WORLD+rank)
            def demo():
                data = reader.batch(rng.sample(options,3))
                return tuple(v.cuda(non_blocking=True) for v in data)
            start = time.monotonic()
            trace,_,buf,_ = play(dm if kind=='dm' else rd,eye,hud,net,kind,
                                 670000+step*WORLD+rank,train=True,smoke=args.smoke)
            score = summary(trace,kind=='dm')
            metrics = update(ddp,opt,buf,trace,demo,step,rank)
            del trace,buf
            decisions += score['decisions']
            stage = 'tdm' if step+1==args.dm else 'final' if step+1==args.dm+args.rounds else None
            if rank==0:
                state = dict(net=net.state_dict(),optimizer=opt.state_dict(),index=version,
                             schedule=(args.dm,args.rounds,args.worlds),step=step+1,decisions=decisions,
                             source=f'wave{last}.pt',rolling=True)
                write(latest,state)
                if stage or (step+1)%8==0:
                    write(root/f'rl_{stage or step+1}.pt',state)
            report(root,'rl_train',kind=kind,step=step+1,cumulative=decisions,
                   seconds=time.monotonic()-start,**score,**metrics)
            if stage:
                evaluate(stage)
        report(root,'done',decisions=decisions)
        dist.barrier()
