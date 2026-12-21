"""Model 7 stereo PPO for private cs2.c worlds, following the human-only BC recipe."""
import argparse
from contextlib import nullcontext
from datetime import timedelta
import gc
import hashlib
import json
import os
import random
import time

import torch
from torch import nn
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from . import squad69_stream as feed
from .decoder import Decoder,execute
from .pro_monitor import Displacement,benchmark
from .pro_sampling import sticky_logits
from .pro_supervision import RECIPE
from .quick_play import Live, SharedCamera
from .quick_team import log,store
from .single import CHANNELS
from .single_live import TRAIN
from .single_ppo import ratios
from .sound_events import Scene
from .squad65 import mean
from .squad65_play import setup
from .squad69_long import imitation
from .squad69_ppo import BUDGET,choose,worlds,returns as legacy_returns
from .squad69_style import adjustment,demo_histograms
from .team_env import activity
from .team_study import ROOT
from .team_study_full import sensory
from .team_study_net import build

ARM='null_xy_deep'
RATES=dict(planner=1e-5,perception=1e-5,actor=5e-5,critic=3e-4)
INDIVIDUAL_GAMMA=.995
TEAM_GAMMA=.999
EVAL=Decoder(sigma=0.,temp=TRAIN.temp,hold=TRAIN.hold)
REHEARSAL_BATCH=16
BC_WEIGHT=.05
MAX_KL=.025
M=10**6


def returns(trace,value,style,mode):
    return legacy_returns(trace,value,style,mode,individual_gamma=INDIVIDUAL_GAMMA,
                          team_gamma=TEAM_GAMMA)


def action_logits(p, *, movement_temp=None):
    # The .70 sampling temperature becomes .35 for movement axes only.
    # Keep ordinary BC logits for the human rehearsal loss.
    scale=2 if movement_temp is None else EVAL.temp/movement_temp
    return torch.cat((p[...,:2],scale*p[...,2:8],p[...,8:]),-1)


def sticky_policy(p,previous,reset):
    """Conditional logits in Decoder units. Movement is drawn at tick zero only."""
    p=action_logits(p.float(),movement_temp=1.)
    axes=p[...,2:8].unflatten(-1,(2,3))
    axes=sticky_logits(axes,previous[...,None,:],reset[...,None],TRAIN.temp)
    return torch.cat((p[...,:2],axes.flatten(-2),p[...,8:]),-1)


def replay_policy(p,trace):
    # Condition on the action that actually reached the simulator, never on a
    # resampled action or another player's final direction.
    live=trace[...,12]>0
    previous=F.pad(trace[...,:-1,5:7],(0,0,1,0))
    reset=trace[...,17].bool() | ~live | ~F.pad(live[...,:-1],(1,0))
    return sticky_policy(p,previous,reset)


class Camera(SharedCamera):
    record=True


class Memory:
    """One rollout only. Recompute all trainable features for each PPO epoch."""
    def __init__(self,n,t,device,*,offload=False):
        self.offload=offload
        def buf(*dims,dtype=torch.float32):
            # Two full round worlds can use >11 GB for RGB and patches alone.
            # Store complete time slices contiguously for asynchronous transfers.
            if offload:
                return torch.empty(t,n,*dims,device='cpu',pin_memory=True,dtype=dtype).transpose(0,1)
            return torch.empty(n,t,*dims,device=device,dtype=dtype)
        self.data=(buf(240,320,3,dtype=torch.uint8),buf(300,384,dtype=torch.bfloat16),
                   buf(440),buf(2,1500))

    def record(self,t,eye):
        for x,y in zip(self.data,(eye.rgb,*eye.frozen_inputs,eye.pcm),strict=True):
            x[:,t].copy_(y,non_blocking=self.offload)

    def inputs(self,i,trace):
        s,t=trace.shape[:2]
        assert s in (1,5) and t%8==0
        live=trace[...,12]>0
        fresh=trace[...,17].bool()
        if s==1:
            live=F.pad(live,(0,0,0,4))
            fresh=F.pad(fresh,(0,0,0,4),value=True)
        seat,frame=torch.where(live)
        idx=seat*t+frame
        if self.offload:
            # Synchronize the preceding D2H copies before indexing CPU tensors.
            ids,times=(i*s+seat).cpu(),frame.cpu()
            rgb,p,m,pcm=(x[ids,times].to(trace.device) for x in self.data)
        else:
            rgb,p,m,pcm=(x[i*s+seat,frame] for x in self.data)
        return rgb,p,m,fresh[seat,frame],idx,pcm,live,fresh


@torch.no_grad()
def collect(env,eye,net,critic,hud,mode,seed,smoke,*,evaluate=False,movement_temp=None,
            movement_sampler=None,sticky50=False,offload_rollout=False,observer=None):
    if sticky50 and (movement_temp is not None or movement_sampler is not None):
        raise ValueError('sticky50 already defines the movement distribution')
    if movement_sampler is not None and not evaluate:
        raise ValueError('alternative movement sampling is evaluation-only')
    if movement_temp is not None and (not evaluate or not 0 < movement_temp < float('inf')):
        raise ValueError('movement temperature overrides require evaluation and a positive finite value')
    net.eval()
    w,n,s=env.count,env.n,env.seats
    frames=64 if smoke else 960 if env.dm else 2496
    if mode=='ffa':
        env.start(seed)
        if evaluate:
            initial=torch.cat((env.scan()[:,:env.participants,:12].flatten(1),env.ids()),1)
    else:
        initial=setup(env,seed,'dm' if env.dm else mode if evaluate else 'mixed')
    scoreboard=evaluate and (mode=='ffa' or (mode=='tdm' and observer is not None))
    if scoreboard:
        # Respawns clear the in-world counters. Track every slot across lives.
        env.match_totals=initial.new_zeros(w,env.participants,2)
    eye.begin()
    eye.device_ticks.zero_()
    net.max_groups=frames//8
    ctl=Live(net,w,seats=s,critic=critic)
    rng=torch.Generator(device='cuda').manual_seed(seed+50001)
    memory=None if evaluate else Memory(n,frames,'cuda',offload=offload_rollout or mode=='round')
    decoder=EVAL if evaluate else TRAIN
    done=torch.zeros(w,dtype=torch.bool,device='cuda')
    trace,buf=[],[]
    if sticky50:
        previous=torch.zeros(n,2,device='cuda')
        was_live=torch.zeros(n,dtype=torch.bool,device='cuda')
    for t in range(frames):
        eye.listen(env.worlds)
        env.project()
        rows=env.scan(contact=True)
        prior=env.select(rows)
        live=((prior[...,7]>0)&~done[:,None]).flatten()
        fresh=eye.reset.clone()
        rgb=env.view()
        if s==5:
            hud(rgb,rows[:,:10].repeat_interleave(5,0),env.ids().flatten())
        eye.rgb.copy_(rgb)
        h,_=eye.controls()
        if not evaluate:
            memory.record(t,eye)
        p,v=ctl(h,live,fresh)
        # Store the actual behavior distribution so PPO logp and KL have
        # exactly the same history and mixture as the draw.
        p=(sticky_policy(p,previous,fresh | ~was_live | ~live) if sticky50
           else action_logits(p,movement_temp=movement_temp))
        params=p.split(CHANNELS,-1)
        raw=(decoder.draw(params,rng) if movement_sampler is None
             else movement_sampler.draw(params,rng,fresh))
        u=execute(raw).masked_fill_(~live[:,None,None],0.)
        if observer is not None:
            observer(u,net.current[2])
        if sticky50:
            previous,was_live=u[:,0,2:4],live
        ev=env.play(u).view(w,s,8).clone()
        after=env.scan()
        if scoreboard:
            env.match_totals.add_(after[:,:env.participants,9:11]-rows[:,:env.participants,9:11])
        record=activity(prior,env.select(after),ev)
        del after
        trace.append(torch.cat((prior[...,:5],u[:,0,2:4].view(w,s,2),record,ev[...,1:4],
                                ev[...,5:6],fresh.view(w,s,1),u[...,9].amax(-1).view(w,s,1)),-1))
        if not evaluate:
            buf.append((p,v,raw,live))
        done |= ev[:,0,1].bool()
        eye.reset.copy_((ev[...,7].flatten()==0)|done.repeat_interleave(s))
        if env.dm:
            if t+1<frames:
                env.reset_done()
        elif t%32==31 and done.all().item():
            break
    data=torch.stack(trace,2)
    if not smoke and (data[...,13].sum(2)!=1).any():
        raise RuntimeError('missing or duplicate terminal')
    if not torch.isfinite(data).all():
        raise RuntimeError('invalid trace')
    if not eye.distinct and not (smoke and evaluate):
        raise RuntimeError('silent stereo rollout')
    if evaluate:
        if scoreboard:
            totals=env.match_totals.gather(1,env.ids()[...,None].expand(-1,-1,2))
            if not torch.equal(totals,data[...,10:12].sum(2)):
                raise RuntimeError('full-match scoreboard disagrees with player events')
        if not smoke and not env.dm and (data[...,14].sum(2).abs()!=1).any():
            raise RuntimeError('invalid round result')
        return data,initial,None
    batch=tuple(torch.stack(c,1).unflatten(0,(w,s)) for c in zip(*buf))
    if not torch.equal(batch[-1],data[...,12]>0):
        raise RuntimeError('invalid active seats')
    return data,memory,batch[:3]


class Learner(nn.Module):
    def __init__(self,net):
        super().__init__()
        self.net=net
        self.sticky50=False
        self.critic=nn.Sequential(nn.LayerNorm(320),nn.Linear(320,192),nn.SiLU(),nn.Linear(192,2))
        nn.init.zeros_(self.critic[-1].weight)
        nn.init.zeros_(self.critic[-1].bias)

    def optimizer(self):
        parts={key:[] for key in RATES}
        for name,p in self.net.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith(('planner.','observation.','v7.','intent.')):
                key='planner'
            elif name.startswith(('audio.','sound.','trunk.','image.','fuse.','sem.','local.','mix.','score.','detect.')):
                key='perception'
            else:
                key='actor'
            parts[key].append(p)
        parts['critic']=list(self.critic.parameters())
        return torch.optim.AdamW([dict(name=k,params=p,lr=RATES[k],base=RATES[k])
                                  for k,p in parts.items()],weight_decay=.01,fused=True)

    def forward(self,packed,trace,old,raw,short,shared,adv,anchor):
        # One independent world at a time. No mixing across time, teams or lives.
        s=trace.size(0)
        device=trace.device.type
        offload=(torch.autograd.graph.save_on_cpu(pin_memory=True)
                 if device=='cuda' and len(packed[0])>4800 else nullcontext())
        with offload,torch.autocast(device,dtype=torch.bfloat16,enabled=device=='cuda'):
            p,v=sensory(self.net,packed,tile=getattr(self,'tile',128),critic=self.critic)
        p,v=(replay_policy(p[:s],trace) if self.sticky50 else action_logits(p[:s])),v[:s]
        ticks=trace[...,12]
        live=ticks>0
        mask=torch.arange(4,device=trace.device)<ticks[...,None]
        delta,distance=ratios(p,old,raw,mask)
        ratio=delta.clamp(-10,10).exp()
        actor=-mean(torch.minimum(adv*ratio,adv*ratio.clamp(.8,1.2)),live)
        critic=mean(F.smooth_l1_loss(v[...,0],short,reduction='none'),live)
        if s>1:
            pooled=(v[...,1]*live).sum(0)/live.sum(0).clamp_min(1)
            critic=.5*(critic+mean(F.smooth_l1_loss(pooled,shared,reduction='none'),live.any(0)))
        bc=actor.new_zeros(())
        if anchor is not None:
            data,valid,action,pose=anchor
            with torch.autocast(device,dtype=torch.bfloat16,enabled=device=='cuda'):
                a,z,_=sensory(self.net,data,tile=getattr(self,'anchor_tile',256))
            bc=imitation(a,action,valid[...,None].expand_as(action[...,0]))[0]
            bc=bc+RECIPE['trajectory']*self.net.losses(z.float(),None,pose[None])[0]
        info=torch.stack((mean(distance,live),mean(ratio,live),mean((ratio-1).abs(),live),
                          actor,critic,bc,mean((p-old).abs().mean((-1,-2)),live)))
        return actor+.3*critic+BC_WEIGHT*bc,info.detach()


def update(ddp,opt,memory,trace,batch,style,anchor,mode,seed,rate,smoke=False):
    old,value,raw=batch
    short,shared,adv=returns(trace,value,style,mode)
    rng=random.Random(seed)
    ddp.train()
    for g in opt.param_groups:
        g['lr']=g['base']*rate
    metrics=[]
    combat=next((g['params'] for g in opt.param_groups if g['name']=='combat'),[])
    before=[p.detach().clone() for p in combat]
    kl=0.
    for epoch in range(1 if smoke else 3):
        order=list(range(len(trace)))
        rng.shuffle(order)
        for i in order:
            opt.zero_grad(set_to_none=True)
            loss,stats=ddp(memory.inputs(i,trace[i]),trace[i],old[i],raw[i],short[i],shared[i],adv[i],anchor)
            loss.backward()
            # Stop on the worst rank. An unrelated world cannot hide a bad ratio.
            worst=stats[0].clone()
            dist.all_reduce(worst,op=dist.ReduceOp.MAX)
            dist.all_reduce(stats)
            stats/=dist.get_world_size()
            kl=worst.item()
            if not torch.isfinite(stats).all() or not metrics and kl>MAX_KL:
                raise RuntimeError(f'PPO replay check failed {stats.tolist()}, max KL {kl}')
            if kl>MAX_KL:
                break
            torch.nn.utils.clip_grad_norm_(ddp.parameters(),.8,error_if_nonfinite=True)
            if combat:
                combat_grad=torch.stack([p.grad.square().sum() for p in combat]).sum().sqrt()
            opt.step()
            metrics.append(stats)
        if kl>MAX_KL:
            break
    factor=.5 if kl>MAX_KL else 1.1 if kl<.012 else 1.
    info=dict(zip(('kl','ratio','absolute_ratio_error','actor','critic','human_bc','mean_change'),
                  torch.stack(metrics).mean(0).tolist()))
    info.update(updates=len(metrics),first_kl=metrics[0][0].item(),first_ratio=metrics[0][1].item(),
                last_max_kl=kl,lr_scale=rate,lrs={g['name']:g['lr'] for g in opt.param_groups})
    if combat:
        info['combat_change_norm']=torch.stack([
            (p.detach()-start).square().sum() for p,start in zip(combat,before)
        ]).sum().sqrt().item()
        info['combat_grad_norm']=combat_grad.item()
    opt.zero_grad(set_to_none=True)
    return min(1.,max(.001,rate*factor)),info


def load_bc(src,index,*,test=False):
    state=torch.load(src,map_location='cpu',weights_only=True,mmap=True)
    cfg=state['config']
    if (cfg['tag']!=ARM or cfg['index']!=index or cfg.get('supervision')!=RECIPE
            or cfg['stereo']!='steam-balanced' or len(cfg['maps'])!=7):
        raise ValueError('incompatible BC data, model or supervision')
    if not test and (cfg['smoke'] or state['step']!=cfg['steps'] or state['seen']!=cfg['total']):
        raise ValueError('production PPO requires the completed supervised pass')
    net=build(ARM,cfg['seed'])
    net.load_state_dict({k:v for k,v in state['net'].items() if not k.startswith('ally.')},strict=True)
    return Learner(net),dict(index=index,schedule=cfg['schedule'],step=state['step'],seen=state['seen'],
                             seed=cfg['seed'],supervision=cfg['supervision'])


class Rehearsal:
    """A fresh human Dust II training window per rollout, with no simulator labels."""
    def __init__(self,front,rows,roads):
        self.online=feed.Online(front,roads,None)
        self.online.switch('de_dust2')
        self.rows=[r for r in rows.values() if r['map']=='de_dust2' and r['split']=='train'
                   and any(c[1]-c[0]>=64 and c[-1]>=64 for c in r['clips'])]

    def sample(self,seed):
        rng=random.Random(seed)
        row=rng.choice(self.rows)
        source=feed.load_replay(row,0)
        demo=source[0]
        clips=[c for c in row['clips'] if c[1]-c[0]>=64 and c[-1]>=64]
        rng.shuffle(clips)
        for start,end,stop,slots,_ in clips:
            # Pick a valid human decision and a containing chronological window.
            choices=demo.valid[start:end,slots].all(-1).any(-1).nonzero()[0]
            target=start+int(rng.choice(choices))
            lo=rng.randint(max(start,target-63),min(target,end-64))
            n=int(demo.valid[lo:lo+64,slots].all(-1).sum())
            clip=(lo,lo+64,stop,slots,n)
            human=feed.read_clip(source,clip)
            pcm=Scene(demo.map,seed=seed).replay(demo,clip,source[3])
            return self.online.human((*human,torch.from_numpy(pcm)),render_batch=REHEARSAL_BATCH)
        raise ValueError(f'no valid rehearsal window in {demo.sha}')


def benchmark_stats(trace):
    stats=torch.stack(((trace[...,12]>0).sum(),trace[...,10].sum(),trace[...,11].sum(),
                       trace[...,8].sum(),trace[:,0,:,14].sum()))
    dist.all_reduce(stats)
    return stats.tolist()


def resumed_identity(base,state,switch_at):
    """Only permit an explicit one-way sampler change at a completed rollout."""
    saved=state['identity']
    if switch_at is not None:
        if (saved!=base or state['step']!=switch_at or state['pending'] is not None
                or not state['optimizer']['state']):
            raise ValueError('expected a completed independent PPO save at the requested step')
        start=switch_at
        seen=sum(sum(g.values()) for g in state['counts'])
    elif 'movement' in saved:
        start=saved['movement']['after_step']
        seen=saved['movement']['after_decisions']
        if not (0<start<=state['step'] and 0<seen<=sum(sum(g.values()) for g in state['counts'])):
            raise ValueError('invalid sampler transition')
    elif saved==base:
        return base
    else:
        raise ValueError('checkpoint lineage changed')
    result=dict(base,version=3,movement=dict(kind='sticky50',temperature=1.,repeat=.5,
                                           after_step=start,after_decisions=seen))
    if switch_at is None and saved!=result:
        raise ValueError('checkpoint lineage changed')
    return result


def add_combat_group(learner,optimizer):
    # Keep every original Adam slot and its ordering, including the critic.
    # Only the newly fitted readout starts with fresh PPO moments.
    head=learner.net.combat.requires_grad_(True).train()
    optimizer.add_param_group(dict(name='combat',params=head.parameters(),
                                   lr=RATES['actor'],base=RATES['actor']))


def combat_start(parent,learner,optimizer,base):
    from .pro_sft_fit import install
    state=torch.load(parent/'latest.pt',weights_only=True,map_location='cpu',mmap=True)
    identity=resumed_identity(base,state,None)
    if (state['step']!=913 or choose(state['counts'])!=(2,'round')
            or any(state['counts'][2].values()) or not state['optimizer']['state']
            or identity.get('movement',{}).get('kind')!='sticky50'):
        raise ValueError('expected the original 30M sticky50 PPO boundary')
    path=parent/'sft913'/'paired'/'C-1.pt'
    saved=torch.load(path,weights_only=True,map_location='cpu')
    row=saved['metrics'][0]
    with (parent/'step913.pt').open('rb') as f:
        sha=hashlib.file_digest(f,'sha256').hexdigest()
    meta=dict(step=913,counts=[dict(c) for c in state['counts']],sha256=sha)
    if (saved['parent']!=meta or saved['arm']!='C' or not saved['direct'] or saved['weighted']
            or len(saved['metrics'])!=1 or row['draws']!=1024000
            or row['sample_hash']!='3047a90b25c4ef3d7a906cc016597a81a66f73a2d84f544c3950b710c2e7a892'):
        raise ValueError('expected the matched first-phase C readout')
    snapshot=torch.load(parent/'step913.pt',weights_only=True,map_location='cpu',mmap=True)
    if (snapshot['config']['identity']!=identity or snapshot['counts']!=state['counts']
            or any(not torch.equal(p,state['model']['net.'+k]) for k,p in snapshot['net'].items())):
        raise ValueError('optimizer snapshot and combat parent disagree')
    learner.load_state_dict(state['model'],strict=True)
    optimizer.load_state_dict(state['optimizer'])
    install(learner.net,path,meta)
    add_combat_group(learner,optimizer)
    identity=dict(identity,version=4,combat=dict(parent=meta,arm='C',mode='both',
                  digest=saved['digest'],draws=row['draws'],sample_hash=row['sample_hash'],
                  rate=RATES['actor'],drift_reference='step913_after_sft'))
    return state,identity


DETECTOR_PATH=('image','sem','local','mix','fuse','detect')


def lock_detector(net):
    # The hard threshold and argmax in Combat must not change during PPO
    # replay. Keep the 16 Hz pooling, cross-attention and combat MLP trainable.
    # Freeze after optimizer construction to retain every historical Adam slot.
    for name in DETECTOR_PATH:
        getattr(net,name).requires_grad_(False)


def validate_combat_resume(state,expected):
    saved=state['identity']
    # Early mixed saves serialized the mutable budget cursor twice. Repair
    # only that exact alias, with the original snapshot as the authority.
    combat=saved.get('combat',{})
    parent=combat.get('parent',{})
    if parent.get('counts') is state['counts']:
        origin=dict(parent,counts=expected['combat']['parent']['counts'])
        saved=dict(saved,combat=dict(combat,parent=origin))
    if 'detector_lock' in saved:
        start=saved['detector_lock']['after_step']
        if not 913<=start<=state['step']:
            raise ValueError('invalid detector transition')
        expected=dict(expected,detector_lock=dict(after_step=start,modules=DETECTOR_PATH))
    if saved!=expected or state['step']<913:
        raise ValueError('combat branch changed')
    return expected


def train(args,rank):
    rows,roads,index=feed.manifest()
    source=ROOT/args.name/ARM
    root=source/(f'ppo_smoke_{args.step}' if args.smoke else 'ppo')
    if args.combat913:
        root=source/'ppo_combat913'
    root.mkdir(exist_ok=True)
    latest=root/'latest.pt'
    if latest.exists() and not args.resume:
        raise FileExistsError(latest)
    src=source/f'step{args.step}.pt'
    learner,identity=load_bc(src,index,test=args.smoke)
    if identity['step']!=args.step:
        raise ValueError('BC snapshot number mismatch')
    identity.update(budget=BUDGET,world_size=dist.get_world_size(),smoke=args.smoke,
                    sha256=hashlib.sha256(src.read_bytes()).hexdigest(),rates=RATES,
                    version=2,individual_gamma=INDIVIDUAL_GAMMA,team_gamma=TEAM_GAMMA,
                    bc_weight=BC_WEIGHT,clip=.2,noise=TRAIN.sigma,temperature=TRAIN.temp)
    drift=Displacement(learner) if not rank and not args.combat913 else None
    learner.cuda()
    optimizer=learner.optimizer()
    counts=[{k:0 for k in stage} for stage in BUDGET]
    recent={}
    rate=.025
    step=0
    pending=True
    if args.combat913:
        state,identity=combat_start(source/'ppo',learner,optimizer,identity)
        drift=Displacement(learner) if not rank else None
    if args.resume:
        state=torch.load(latest,map_location='cpu',mmap=True,weights_only=True)
        if args.combat913:
            identity=validate_combat_resume(state,identity)
        else:
            identity=resumed_identity(identity,state,args.switch_sticky50_at)
        learner.load_state_dict(state['model'],strict=True)
        optimizer.load_state_dict(state['optimizer'])
    if args.resume or args.combat913:
        learner.sticky50='movement' in identity
        step,counts,rate=state['step'],state['counts'],state['rate']
        pending=state['pending'] if args.resume else True
        recent={k:t.cuda() for k,t in state['recent'].items()}
        del state
        if args.until and step>=args.until:
            return
    if args.combat913:
        identity.setdefault('detector_lock',dict(after_step=step,modules=DETECTOR_PATH))
        lock_detector(learner.net)
    ddp=DDP(learner,device_ids=[rank],gradient_as_bucket_view=True,broadcast_buffers=False,
            find_unused_parameters=True)
    def report(kind,**entries):
        if not rank:
            log(root,kind,timestamp=time.time(),**entries)
    def save(snapshot):
        if not rank:
            if snapshot:
                store(root/f'step{step}.pt',dict(net=learner.net.state_dict(),step=step,
                      counts=counts,config=dict(tag=ARM,identity=identity)))
            store(latest,dict(identity=identity,step=step,counts=counts,rate=rate,pending=pending,
                              model=learner.state_dict(),optimizer=optimizer.state_dict(),recent=recent))
        dist.barrier()
    if args.switch_sticky50_at is not None:
        # Snapshot the untouched policy, with both evaluation samplers pending.
        pending=False
        save(True)
    sampler='sticky50' if learner.sticky50 else 'independent'
    report('ppo_start',identity=identity,step=step,counts=counts,sampler=sampler,lr_scale=rate)
    front=feed.Frozen(batch=REHEARSAL_BATCH)
    bank=feed.load_scenes()
    hud=feed.TeamHUD('cuda')
    human=demo_histograms(rows,rank,args.smoke)
    replay=Rehearsal(front,rows,roads)
    if not args.resume:
        save(args.combat913)
    with feed.Renderer(feed.TEAM_BUILD/'libeval.so',feed.ASSET,'de_dust2',30,backend='optix') as r:
        eye=env=key=None
        try:
            while True:
                # Persist the pending check with its weights. On resume the last
                # completed summary is reused, or the interrupted check reruns.
                if pending is not None:
                    if eye is not None:
                        eye.close()
                        del learner.net.current
                        eye=env=key=None
                        gc.collect()
                        torch.cuda.empty_cache()
                    benchmark(root,step,counts,pending,args.smoke,learner,drift,r,bank,
                              front.vision,hud,collect,report)
                    pending=None
                current=choose(counts,args.smoke)
                if current is None or (args.until and step>=args.until):
                    break
                stage,mode=current
                seen=sum(sum(g.values()) for g in counts)
                easy=stage==0 and seen<5*M
                if (mode,easy)!=key:
                    if eye is not None:
                        eye.close()
                        del learner.net.current
                        eye=env=None
                        gc.collect()
                        torch.cuda.empty_cache()
                    key=mode,easy
                    w=2 if args.smoke else dict(ffa=8,tdm=2,round=2)[mode]
                    env=worlds(r,bank,mode,w,easy)
                    with torch.no_grad():
                        eye=Camera(env,learner.net,front.vision)
                seed=7190000+4*step+rank
                start=time.monotonic()
                trace,memory,batch=collect(env,eye,learner.net,learner.critic,hud,mode,seed,args.smoke,
                                           sticky50=learner.sticky50)
                n,k,d,damage,result=benchmark_stats(trace)
                if n<=0:
                    raise RuntimeError('empty training rollout')
                elapsed=time.monotonic()-start
                style,coverage=adjustment(trace,human,recent,.02*min(1.,seen/(2*M)),mode)
                anchor=replay.sample(seed)
                rate,metrics=update(ddp,optimizer,memory,trace,batch,style,anchor,mode,seed,rate,args.smoke)
                del trace,memory,batch,anchor,style
                counts[stage][mode]+=int(n)
                step+=1
                nxt=choose(counts,args.smoke)
                boundary=nxt is None or nxt[0]!=stage
                total=seen+int(n)
                report('ppo_update',step=step,mode=mode,stage=stage+1,counts=counts,seen=total,sampler=sampler,
                       decisions=int(n),kills=int(k),deaths=int(d),damage=damage,outcome=result,
                       rollout_s=elapsed,seconds=time.monotonic()-start,coverage=coverage.item(),
                       gb=torch.cuda.max_memory_allocated()/1e9,**metrics)
                snapshot=boundary or seen//M!=total//M
                if snapshot and (not args.smoke or nxt is None):
                    pending=boundary or (args.combat913 and total//M==31)
                if args.smoke or snapshot or step==1 or step%5==0:
                    save(snapshot)
                if args.until and step>=args.until:
                    if not (args.smoke or snapshot or step==1 or step%5==0):
                        save(True)
        finally:
            if eye is not None:
                eye.close()
            replay.online.close()
    report('ppo_stop',counts=counts,step=step,complete=choose(counts,args.smoke) is None)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('--step',type=int,default=48937)
    parser.add_argument('--stereo',action='store_true',required=True)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--combat913',action='store_true',help='continue step 913 in a separate combat PPO directory')
    parser.add_argument('--switch-sticky50-at',type=int,metavar='STEP')
    parser.add_argument('--until',type=int)
    check=parser.add_mutually_exclusive_group()
    check.add_argument('--check-monitor',action='store_true')
    check.add_argument('--check-rehearsal',action='store_true')
    check.add_argument('--check-sticky50',action='store_true')
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--smoke',action='store_true')
    mode.add_argument('--live-check',action='store_true')
    args=parser.parse_args()
    if args.combat913 and (args.name!='pro19' or args.step!=48937 or args.smoke
                           or args.live_check or args.switch_sticky50_at is not None):
        parser.error('combat continuation requires the production pro19 lineage')
    if args.switch_sticky50_at is not None and (not args.resume or args.switch_sticky50_at<=0
                                               or args.live_check or args.smoke):
        parser.error('switch requires a specific production resume step')
    if (args.check_monitor or args.check_rehearsal or args.check_sticky50) and not args.live_check:
        parser.error('diagnostics require --live-check')
    if not args.name.isidentifier():
        raise ValueError('invalid run name')
    rank=int(os.environ.get('LOCAL_RANK','0'))
    torch.cuda.set_device(rank)
    if os.getenv('M7_SOUND')!='balanced' or os.getenv('M7_HRTF')!='steam' or os.getenv('M6_REPLAY')!='scoped-v5':
        raise ValueError('use the production render and stereo settings')
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.live_check:
            from .pro_check import check,monitor
            (monitor if args.check_monitor or args.check_rehearsal else check)(args)
            return
        dist.init_process_group('nccl',device_id=torch.device('cuda',rank),timeout=timedelta(minutes=20))
        try:
            if dist.get_world_size()!=4:
                raise RuntimeError('expected four ranks')
            train(args,rank)
        finally:
            dist.destroy_process_group()


if __name__=='__main__':
    main()
