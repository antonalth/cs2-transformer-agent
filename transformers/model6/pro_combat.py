"""Matched FFA. Score both visual policies on every POV and swap executed channels."""
import argparse
import ctypes as ct
import gc
import os
import time
from types import SimpleNamespace

import numpy as np
import torch

from . import pro_ppo as p
from . import rl_dm_score as dm

OLD = 'dm112_habits/40'
READOUT = {'bot_bc':'ffa69_images/10000','bot_success':'ffa70_v1h4w400/1600'}
ARMS = ('sticky50','old','mouse','fire','both','independent','keys',*READOUT,'gain')


def legacy(net, options, rgb):
    cfg = SimpleNamespace(**dict(dict(adapt=None,gate=None,gain=1.,sample=False,
                                     temp=dm.DECODER.temp,sigma=dm.DECODER.sigma), **options))
    if not hasattr(cfg,'local_temp'):
        cfg.local_temp = cfg.temp
    actor = dm.make_actor(net,rgb,cfg.local,cfg)
    decoder = (dm.Decoder(temp=cfg.temp,sigma=cfg.sigma,hold=dm.DECODER.hold)
               if cfg.sample else dm.Decoder(temp=0.,sigma=0.))
    steering = dm.make_steering(actor,decoder,dm.Steering(**cfg.steering),cfg.temporal_head,cfg)
    steering.reset_match()
    return actor,steering


def observer(env):
    lib = ct.CDLL(str(dm.DM_BUILD/'libcombat.so'))
    if lib.observer_bytes()!=env.worlds.size(1):
        raise ValueError('observer ABI mismatch')
    ptr = ct.c_void_p
    lib.describe.argtypes = [ptr,ptr,ptr,ct.c_int,ptr,ptr]

    def read(ids):
        out = env.extra.new_zeros(env.n,31,8)
        # describe consumes one world per POV. Team worlds have five POVs
        # sharing one state, in world-major, seat-minor order.
        worlds = env.worlds if env.seats==1 else env.worlds.repeat_interleave(env.seats,dim=0)
        env.check(lib.describe(env.renderer.handle,worlds.data_ptr(),ids.data_ptr(),
                               env.n,out.data_ptr(),env.stream.cuda_stream))
        return out
    return read


def bot_readout(arm):
    # Only use the two supervised MLPs. No previous vision weights, PPO,
    # calibration, movement commands or simulator information in this path.
    state = torch.load(dm.checkpoint_path(READOUT[arm]),map_location='cpu',weights_only=True)
    head = dm.Local(pixels=True)
    head.load_state_dict(state['head'],strict=True)
    return head.cuda().eval()


def combine(arm,new,old):
    if arm=='old':
        return old
    if arm in ('sticky50','independent'):
        return new
    u = new.clone()
    if arm in ('mouse','both','gain') or arm in READOUT:
        u[...,:2] = old[...,:2]
    if arm in ('fire','both') or arm in READOUT:
        u[...,9] = old[...,9]
    if arm=='keys':
        u[...,2:4] = old[...,2:4]
    return u


def pair(env, eye, net, oldnet, options, seed, arm, frames, *, scoreboard=False):
    n = env.n
    probe = arm in READOUT or arm=='gain'
    if not probe:
        actor,steer = legacy(oldnet,options,env.rgb)
    elif arm in READOUT:
        head = bot_readout(arm)
    read = observer(env)
    env.start(seed)
    initial = torch.cat((env.scan()[:,:env.participants,:12].flatten(1),env.ids()),1)
    if scoreboard:
        totals = initial.new_zeros(n,env.participants,2)
    eye.begin()
    eye.device_ticks.zero_()
    net.max_groups = 120
    ctl = p.Live(net,n,seats=1,critic=None)
    rng = torch.Generator(device='cuda').manual_seed(seed+50001)
    oldrng = torch.Generator(device='cuda').manual_seed(seed+10000)
    previous = torch.zeros(n,2,device='cuda')
    was_live = torch.zeros(n,dtype=torch.bool,device='cuda')
    done = torch.zeros_like(was_live)
    logs = []
    for t in range(frames):
        eye.listen(env.worlds)
        env.project()
        rows = env.scan(contact=True)
        prior = env.select(rows)
        live = (prior[:,0,7]>0)&~done
        fresh = eye.reset.clone()
        ids = env.ids().int().contiguous()
        truth = read(ids)
        if scoreboard:
            truth[:,1:1+env.participants,7] = totals[...,1]
        eye.rgb.copy_(env.view())
        h,_ = eye.controls()
        logits,_ = ctl(h,live,fresh)
        params = (p.action_logits(logits) if arm=='independent' else
                  p.sticky_policy(logits,previous,fresh|~was_live|~live))
        new = p.execute(p.EVAL.draw(params.split(p.CHANNELS,-1),rng))
        aux = net.current[2]
        score,idx = aux[...,0].max(-1)
        offset = aux.gather(1,idx[:,None,None].expand(-1,1,4))[:,0,1:3]
        xy = net.image.centers[idx]+net.image.stride*offset
        if probe:
            # One fixed operating point in all three controls. Leave every
            # movement key and secondary button sampled by the new model.
            if arm=='gain':
                old = new.clone()
                old[...,:2] = (3.*new[...,:2]).clamp(-30.,30.)
            else:
                depth = aux[...,3].gather(1,idx[:,None])
                ctrl = head.chunk(head.features(torch.cat([xy,depth],-1)))
                old = p.execute(p.EVAL.draw(ctrl,oldrng))
            old = torch.where((score>0)[:,None,None],old,new)
            targets = torch.cat((xy,score[:,None]),-1).repeat(1,2)
        else:
            actor.reset.copy_(fresh)
            old = steer(actor.controls(),oldrng,fresh,actor.confidence)
            targets = torch.cat((xy,score[:,None],actor.point[:,:2],actor.confidence[:,None]),-1)
        u = combine(arm,new,old).masked_fill(~live[:,None,None],0.)
        previous,was_live = u[:,0,2:4],live
        # The previous-action input tracks the keys and camera actually used.
        if not probe:
            steer.previous = u
        ev = env.play(u).view(n,1,8).clone()
        final = env.scan()
        if scoreboard:
            totals.add_(final[:,:env.participants,9:11]-rows[:,:env.participants,9:11])
        after = env.select(final)
        record = p.activity(prior,after,ev)
        trace = torch.cat((prior[:,0,:5],u[:,0,2:4],record[:,0],ev[:,0,1:4],
                           ev[:,0,5:6],fresh[:,None],u[...,9].amax(-1,keepdim=True)),-1)
        weapon = read(ids)[:,0].clone()
        logs.append((trace,truth,weapon,targets,torch.stack([new,old],1)))
        done |= ev[:,0,1].bool()
        eye.reset.copy_((ev[:,0,7]==0)|done)
        if t+1<frames:
            env.reset_done()
    fields = ('trace','truth','after','targets','actions')
    data = {k:torch.stack(v,1).cpu().numpy() for k,v in zip(fields,zip(*logs),strict=True)}
    data['initial'] = initial.cpu().numpy()
    if scoreboard:
        data['match_scores'] = totals[...,0].cpu().numpy()
        data['ids'] = env.ids().cpu().numpy()
    if not all(np.isfinite(v).all() for v in data.values()):
        raise RuntimeError('invalid data')
    np.testing.assert_array_equal((data['truth'][:,:,1:,2]>0).any(-1),data['trace'][...,7]>0)
    if frames==960 and (not eye.distinct or not done.all()):
        raise RuntimeError('silent or unfinished')
    return data


@torch.no_grad()
def run(args):
    root = p.ROOT/args.name/p.ARM/'ppo'
    base = root/'benchmarks'/f'step{args.step}'
    folder = root/'combat'/f'step{args.step}'
    if args.frames!=960:
        folder = folder/f'smoke{args.frames}'
    folder.mkdir(exist_ok=True,parents=True)
    state = torch.load(root/f'step{args.step}.pt',map_location='cpu',mmap=True,weights_only=True)
    assert state['step']==args.step and state['config']['tag']==p.ARM
    net = p.build(p.ARM,state['config']['identity']['seed'])
    net.load_state_dict(state['net'],strict=True)
    net.cuda().eval()
    del state
    options = oldnet = None
    if any(arm not in READOUT and arm!='gain' for arm in args.arms):
        options = torch.load(dm.checkpoint_path(OLD),weights_only=True,map_location='cpu',mmap=True)['dm']
        oldnet = dm.Network(OLD).requires_grad_(False)
    bank = p.feed.load_scenes()
    vision = p.feed.encoder(p.feed.VISION)
    seed = 696003+10*args.rank
    with p.feed.Renderer(p.feed.TEAM_BUILD/'libeval.so',p.feed.ASSET,'de_dust2',30,backend='optix') as r:
        for arm in args.arms:
            path = folder/f'{arm}-{args.rank}.npz'
            if path.exists():
                continue
            start = time.monotonic()
            env = p.worlds(r,bank,'ffa',8)
            eye = p.SharedCamera(env,net,vision)
            try:
                data = pair(env,eye,net,oldnet,options,seed,arm,args.frames)
            finally:
                eye.close()
                if hasattr(net,'current'):
                    del net.current
            control = base/'sticky50' if arm=='sticky50' else base
            trace = data['trace']
            with np.load(control/f'ffa-{args.rank}.npz') as ref:
                np.testing.assert_array_equal(ref['initial'],data['initial'])
                assert ref['seed']==seed
                identical = np.array_equal(ref['trace'][:,0,:args.frames],trace) if arm in ('independent','sticky50') else None
            with path.with_suffix('.tmp').open('wb') as f:
                np.savez_compressed(f,seed=seed,old=READOUT.get(arm,'gain' if arm=='gain' else OLD),**data)
            path.with_suffix('.tmp').replace(path)
            print(arm,args.rank,'kills/deaths',trace[...,10:12].sum((0,1)),'parity',identical,
                  'GB',round(torch.cuda.max_memory_reserved()/1e9,2),'seconds',round(time.monotonic()-start,1),flush=True)
            del eye,env
            gc.collect()
            torch.cuda.empty_cache()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('step',type=int)
    parser.add_argument('rank',type=int,choices=range(4))
    parser.add_argument('--arms',choices=ARMS,nargs='+',default=ARMS[:5])
    parser.add_argument('--frames',type=int,default=960)
    args = parser.parse_args()
    if not (args.name.isidentifier() and 1<=args.frames<=960 and
            os.getenv('M6_REPLAY')=='scoped-v5' and os.getenv('M7_SOUND')=='balanced'
            and os.getenv('M7_HRTF')=='steam'):
        parser.error('expected production replay, sound and a valid tag/duration')
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(.15)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)
