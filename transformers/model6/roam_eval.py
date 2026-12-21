"""Paired 20-second cs2.c solo navigation, with no simulator state entering any policy."""
import argparse
import hashlib
import time

import torch

from .decoder import Decoder
from .dm_steering import Steering
from .executor_data import ASSET,BUILD,WORK,Display,Renderer,read,write
from .executor_eval import Live,compile_bridge,start
from .rl_dm_score import make_actor,make_steering
from .roam_live import EMPTY,GROUPS,Execution,Movement,planner
from .round_policy import DECODER,checkpoint_path
from .route_dm import BASE
from .route_eval import Follow
from .routes import future
from .slow_report import load
from .teacher_loop import StateArena
from .team_policy import Network

WARM = 44*16
LENGTH = 20*16


class Incumbent:
    """Run a complete DM network in a single-player arena. Use its own visual history."""
    def __init__(self,env,key):
        name = BASE[key]
        cfg = argparse.Namespace(**load(checkpoint_path(name))['dm'])
        decoder = Decoder(temp=cfg.temp,sigma=cfg.sigma,hold=DECODER.hold)
        self.actor = make_actor(Network(name).requires_grad_(False),env.rgb,cfg.local,cfg,record=True)
        self.base = make_steering(self.actor,decoder,Steering(**cfg.steering),cfg.temporal_head,cfg)

    def reset(self,seed):
        self.base.reset_match()
        self.actor.reset.fill_(True)
        for cache in self.actor.cache:
            cache.zero_()
        self.rng = torch.Generator(device='cuda').manual_seed(seed)

    def __call__(self,fresh):
        return self.base(self.actor.controls(),self.rng,fresh,self.actor.confidence)


def rollout(env,actor,saved,trial,fast,slow,prefix,oracle,seed,*,capture=None):
    world,first = saved
    env.renderer.env.copy_(world)
    env.stats.zero_()
    filt = Movement(trial.filter,seed)
    decode = Decoder(temp=0.)
    follow = None
    if not trial.plan:
        fast.reset(seed)
    else:
        fast.reset()
        if slow is not None:
            follow = Follow(slow,prefix[:,WARM-trial.prefix*16:],trial.temp,trial.period,seed,trial.join)
    zeros = prefix.new_zeros(env.n,8,5,dtype=torch.float32)
    phase = torch.arange(8,device='cuda')[:,None].expand(-1,env.n)
    fresh = torch.ones(env.n,dtype=torch.bool,device='cuda')
    commands,poses = [],[]
    for t in range(LENGTH):
        image = env.view()
        if capture is not None:
            capture(t,image)
        if not t and (not torch.equal(first,image) or not torch.equal(world,env.renderer.env)):
            raise ValueError('initial view or simulator snapshot mismatch')
        if trial.plan:
            actor.fresh.fill_(t%16==0)
            h = actor.decode()
            if follow is not None:
                p = follow(h)
            else:
                p = oracle[:,t//8] if trial.plan=='oracle' else zeros
            action = filt(decode(fast(h,p,phase[t%8],fresh)),fresh)
            fast.observe(action)
        else:
            action = filt(fast(fresh),fresh)
            fast.base.previous = action
        # Identical move-only interface for every agent.
        action = action.clone().contiguous()
        action[...,7:] = 0
        env.advance(action)
        commands.append(action[:,0,2:4].byte())
        poses.append(env.observe()[:,:5].clone())
        fresh.fill_(False)
    ticks = env.stats[:,0].long()
    pose = torch.stack(poses,1)
    if not torch.isfinite(pose).all() or not (ticks>0).all():
        raise ValueError('invalid simulation')
    short = ticks<LENGTH*4
    if short.any():
        if not (env.stats[short,5]==1).all():
            raise ValueError('unexpected early termination')
        stop = (torch.arange(LENGTH,device='cuda')+1)*4>=ticks[:,None]
        pose[...,[0,1,3,4]] = torch.where((short[:,None]&stop)[...,None],
                env.stats[:,None,8:12],pose[...,[0,1,3,4]])
    return dict(pose=pose,keys=torch.stack(commands,1),ticks=ticks)


@torch.no_grad()
def evaluate(root,args):
    torch.manual_seed(6319)
    ds = read(root,args.split)
    cases = GROUPS[args.arm]
    n = len(ds['names'])
    batch = 64
    reference = ds['pose'][:,WARM:WARM+LENGTH+1]
    torch.testing.assert_close(reference[:,0],ds['init'][:,1,:5],atol=0.,rtol=0.)
    oracle = future(ds['pose'][:,WARM:],LENGTH)
    snapshots = []
    results = {name:[] for name in cases}
    bridge = compile_bridge()
    begin = time.monotonic()
    with Renderer(BUILD/'libm6render.so',ASSET,'de_dust2',batch,backend='optix') as renderer:
        env = StateArena(renderer,BUILD/'libm6sim.so')
        env.display = Display(renderer,WORK,mesh=True)
        env.check_state(6321)
        env.verify(6321)
        actor = Live(env)
        fast,slow = {},{}
        for case in cases:
            trial = EMPTY[case]
            exe = trial.executor if trial.plan else trial.base
            if exe not in fast:
                fast[exe] = Execution(root,exe) if trial.plan else Incumbent(env,trial.base)
            if trial.plan not in ('','oracle','visual') and trial.plan not in slow:
                slow[trial.plan] = planner(root,trial.plan)
        for i in range(0,n,batch):
            ids = torch.arange(i,i+batch,device='cuda').clamp_max(n-1)
            size = min(n-i,batch)
            saved = start(env,bridge,ds['init'][ids],6830+i)
            snapshots.append(hashlib.sha256(saved[0][:size].cpu().numpy().tobytes()).hexdigest())
            for case in cases:
                trial = EMPTY[case]
                exe = trial.executor if trial.plan else trial.base
                row = rollout(env,actor,saved,trial,fast[exe],slow.get(trial.plan),
                              ds['h'][ids,:WARM],oracle[ids],63000+i)
                results[case].append({k:v[:size].cpu() for k,v in row.items()})
                print('ran',case,i+size,'of',n,round(time.monotonic()-begin,1))
    records = {case:{k:torch.cat([r[k] for r in rows]) for k in rows[0]} for case,rows in results.items()}
    y = ds['action'][:,WARM:WARM+LENGTH,0,2:4].byte()
    write(root/f'{args.split}_{args.arm}.pt',dict(names=ds['names'],snapshots=snapshots,results=records,
          human=reference.cpu(),keys=y.cpu()))
    print('saved roam_evaluate',args.split,args.arm)
