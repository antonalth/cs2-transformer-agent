"""Closed-loop team rollouts. No FFA or spectator feeds. Each game advances once per step."""
import json
import time

import numpy as np
import torch

from .dm_joint import RecordedDraw
from .dm_steering import Steering, SteeredDecoder
from .executor_data import write
from .rl_pilot import ASSET, Renderer
from .rl_single import restore
from .rl_single_cache import decoder
from .round_env import load_scenes
from .single import Stream, CHANNELS
from .single_live import Eyes, TRAIN
from .squad65 import ARMS, LivePlan
from .squad65_hud import TeamHUD
from .team_env import TEAM_BUILD, TeamWorlds, activity


def setup(env,seed,kind):
    env.kind.fill_(3)
    if kind=='late':
        env.kind.fill_(1)
    if kind=='mixed':
        env.kind[1::2] = 1
    if kind in ('late','mixed'):
        env.seed = seed
        env.reset_done(force=True)
        env.project()
    else:
        env.start(seed)
    rows = env.scan()
    init = torch.cat((rows[:,:10,:12].flatten(1),env.ids(),env.extra[::5,3:4]),1)
    if not (env.select(rows)[:,:,7]>0).any(1).all():
        raise ValueError('empty starting team')
    return init


@torch.no_grad()
def play(env,eye,hud,net,kind,seed,*,train=False,baseline=False,comm=True,smoke=False,probe=None,
         branch=None,benchmark_steps=None):
    net.eval()
    w,n = env.count,env.n
    initial = setup(env,seed,kind)
    if hasattr(eye,'bind_worlds'):
        eye.bind_worlds(env)
    eye.begin()
    ctl = Stream(net) if baseline else getattr(net,'stream',LivePlan)(net,w,comm)
    draw = RecordedDraw(TRAIN if train else decoder(eye.cfg))
    config = eye.cfg.steering
    filt = Steering(**{k:config[k] for k in ('smooth','gentle','damping')})
    decode = SteeredDecoder(filt,draw,eye.rgb,eye.cfg.threshold)
    if probe is not None:
        decode = probe.configure(decode)
    rng = torch.Generator(device='cuda').manual_seed(seed+50001)
    trace,buf = [],[]
    complete = torch.zeros(w,dtype=torch.bool,device='cuda')
    start = time.monotonic()
    length = benchmark_steps or (64 if smoke else 960 if env.dm else 2496)
    for t in range(length):
        if hasattr(eye,'listen'):
            eye.listen(env.worlds)
        env.project()
        rows = env.scan(contact=True)
        prior = env.select(rows)
        live = ((prior[...,7]>0) & ~complete[:,None]).flatten()
        fresh = eye.reset.clone()
        rgb = env.view()
        if hud is not None:
            hud(rgb,rows[:,:10].repeat_interleave(5,0),env.ids().flatten())
        eye.rgb.copy_(rgb)
        h,x = eye.controls()
        if baseline:
            p,v = ctl(h,x,fresh)
        else:
            features = torch.cat((h,x.bfloat16()),-1)
            p,v = ctl(features,live,fresh)
        if probe is not None:
            p = probe.predict(p,features,live,fresh)
        u = decode(p.split(CHANNELS,-1),rng,fresh,eye.confidence)
        if probe is not None:
            probe.observe(p,u)
        u.masked_fill_(~live[:,None,None],0)
        if hasattr(ctl,'observe_action'):
            ctl.observe_action(u)
        ev = env.play(u).view(w,5,8).clone()
        after = env.select(env.scan())
        record = activity(prior,after,ev)
        trace.append(torch.cat((prior[...,:5],u[:,0,2:4].view(w,5,2),record,ev[...,1:4],
                                ev[...,5:6],fresh.view(w,5,1)), -1))
        if train:
            buf.append((features,live,fresh,p,v,draw.sample))
        complete |= ev[:,0,1].bool()
        eye.reset.copy_((ev[...,7].flatten()==0) | complete.repeat_interleave(5))
        if env.dm:
            if t+1<length:
                env.reset_done()
            if branch is not None and t+9<length and t%16==0:
                branch(t,env,eye,hud,ctl,rng)
        elif t%32==31 and complete.all().item():
            break
    data = torch.stack(trace,2)
    if not smoke and benchmark_steps is None and (not (data[...,13].sum(2)==1).all() or
                      (not env.dm and (data[...,14].sum(2).abs()!=1).any())):
        raise RuntimeError('missing or duplicate terminal')
    if not torch.isfinite(data).all():
        raise RuntimeError('invalid trace')
    episode = tuple(torch.stack(c,1).unflatten(0,(w,5)) for c in zip(*buf))
    info = dict(kind=kind,seed=seed,worlds=w,frames=len(trace),decisions=int((data[...,12]>0).sum()),
                kills=int(data[...,10].sum()),deaths=int(data[...,11].sum()),
                wins=int((data[:,0,:,14]>0).sum()),seconds=round(time.monotonic()-start,2))
    print(net.arm,'TRAIN' if train else 'BENCH',info,flush=True)
    return data,initial,episode,info


def run(args,root,cache,rank,policy,demos,arm=None):
    from .rl_squad65 import BASE
    arm = arm or ARMS[rank]
    training = args.stage=='ppo'
    if args.controls:
        if training:
            raise ValueError('control arms are evaluation only')
        # Compare the same 6.4 checkpoint with and without the new HUD,
        # and remove teammate communication from the two connected arms.
        args.baseline = rank<2
        args.alone = rank>=2
    if args.baseline and training:
        raise ValueError('baseline is evaluation only')
    label = 'reference' if args.baseline else args.label
    suffix = label+('_alone' if args.alone else '')+('_smoke' if args.smoke else '')
    rolling = getattr(args,'rolling',False)
    if rolling:
        suffix += '_rolling'
    if args.controls and rank==1:
        suffix = 'oldhud'
    if training and (root/'ppo.pt').exists() and not args.smoke:
        raise FileExistsError(root)
    net = restore(BASE) if args.baseline else policy(arm, root/(label+'.pt'))
    bank = load_scenes()
    with Renderer(TEAM_BUILD/'libeval.so',ASSET,'de_dust2',args.worlds*5,backend='optix') as r:
        dm = TeamWorlds(r,bank,args.worlds,dm=True,seats=5,spacing=800,reaction=12,inplace=True)
        rd = TeamWorlds(r,bank,args.worlds,dm=False,seats=5,inplace=True)
        eye,hud = Eyes(dm,rolling=rolling),None if suffix=='oldhud' else TeamHUD('cuda')
        if training:
            from .squad65_ppo import fit_rl
            fit_rl(net,eye,hud,dm,rd,demos(cache,'train'),args,root)
            return
        for block in range(args.blocks):
            for i,kind in enumerate(('dm','late','full')):
                seed = args.seed+100*block+i
                path = root/f'{suffix}_{kind}_{seed}.npz'
                if path.exists() and not args.smoke:
                    raise FileExistsError(path)
                trace,start,_,stats = play(dm if kind=='dm' else rd,eye,hud,net,kind,seed,
                                            comm=not args.alone,baseline=args.baseline,smoke=args.smoke)
                np.savez_compressed(path,trace=trace.cpu().numpy(),start=start.cpu().numpy(),
                                    info=json.dumps(stats))
