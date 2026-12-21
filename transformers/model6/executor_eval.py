"""Intervene on human plans in closed-loop cs2.c free roam. No pose corrections."""
import ctypes as ct
import hashlib
import os
from pathlib import Path
import subprocess
import time

import torch

from .decoder import Decoder
from .executor import CADENCE, POINTS, STEPS, Executor, plans, relative, wrap
from .executor_data import ASSET, BUILD, CONTEXT, VISION, WORK, Display, Renderer, backbone, encoder, read, write
from .fast import capture
from .motion import Motion
from .teacher_loop import StateArena

INTERVENTIONS = ('correct','shuffled','suffix','far','zero','single','wrong_rgb','noisy')


def compile_bridge():
    src = Path(__file__).with_name('executor_start.cpp')
    # Multiple ranks can share the same container and /tmp.
    output = f'/tmp/initial-{os.getpid()}.so'
    subprocess.run(['g++','-std=c++17','-Wall','-Wextra','-O2','-I/','-fPIC','-shared',
                    str(src),'-o',output],check=True)
    lib = ct.CDLL(output)
    lib.executor_start.argtypes = [ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int]
    return lib.executor_start


def start(env,bridge,initial,seed):
    env.reset(seed,3)
    world = env.renderer.env.cpu()
    x = initial.float().contiguous().cpu()
    if x.shape != (env.n,2,9):
        raise ValueError('bad pose shape')
    error = bridge(world.data_ptr(),x.data_ptr(),env.n,world.size(1))
    if error:
        raise ValueError(f'bad environment start {error}')
    env.renderer.env.copy_(world)
    torch.testing.assert_close(env.observe()[:,:9],initial[:,1],atol=0.,rtol=0.)
    return world.cuda(),env.view().clone()


def stitch(path, donor, keep):
    """Preserve the prefix exactly and attach donor motion in the last knot's frame."""
    end = path[:,:,keep-1:keep]
    base = donor[:,:,keep-1:keep]
    tail = donor[:,:,keep:]-base
    theta = torch.deg2rad(end[...,3]-base[...,3])
    c,s = theta.cos(), theta.sin()
    x,y = tail[...,0].clone(),tail[...,1].clone()
    tail[...,0] = c*x-s*y
    tail[...,1] = s*x+c*y
    tail = tail+end
    tail[...,3] = wrap(tail[...,3])
    return torch.cat((path[:,:,:keep],tail),2)


def interventions(path,donor,seed):
    # For single, simply mask every waypoint beyond the original four-second
    # horizon. Later local displacements are computed from the same eight knots.
    steps = torch.arange(POINTS,device=path.device)
    unseen = steps[:,None]+steps[None,:]>=POINTS
    single = path.masked_fill(unseen[...,None],0)
    rng = torch.Generator(device=path.device).manual_seed(seed)
    jitter = torch.randn(path.shape,device=path.device,generator=rng)*path.new_tensor([12,12,4,5,3])
    return dict(correct=path, shuffled=donor, suffix=stitch(path,donor,1), far=stitch(path,donor,4),
                zero=torch.zeros_like(path),single=single,wrong_rgb=path,noisy=path+jitter)


class Live:
    """Capture encoder and vision-only backbone with the same one-second resets as training."""
    def __init__(self,env):
        self.rgb = env.rgb
        self.net = backbone()
        self.encoder = encoder(VISION)
        self.motion = Motion(self.rgb.device,env.n,grid=True)
        self.cache = self.net.new_cache(env.n,torch.bfloat16)
        self.fresh = torch.ones(env.n,device=self.rgb.device,dtype=torch.bool)
        for _ in range(4):
            self.step()
        self.decode = capture(self.step)

    def step(self):
        flow = self.motion.live(self.rgb,self.fresh)
        p = self.encoder(self.rgb).bfloat16()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h = self.net.observe(p[:,None],None,None,cache=self.cache,reset=self.fresh,motion=flow)
        return h[:,0].bfloat16().float()


def linear(path):
    # A non-neural control. Constant turn speed with coarse direction keys.
    u = path.new_zeros(len(path),4,11)
    u[...,:2] = path[:,:1,3:]/32.
    f,r = path[:,0,0],path[:,0,1]
    threshold = .35*torch.maximum(f.abs(),r.abs()).clamp_min(40.)
    u[...,2] = ((r < -threshold).float()+2*(r>threshold))[:,None]
    u[...,3] = ((f > threshold).float()+2*(f < -threshold))[:,None]
    return u


def rollout(env,actor,net,saved,path,mode,actions,planner=None):
    world, first = saved
    if (path is None) != (planner is not None):
        raise ValueError('supply exactly one source of plans')
    env.renderer.env.copy_(world)
    env.stats.zero_()
    pos, pred = [], []
    phase = torch.arange(CADENCE,device=world.device)[:,None].expand(-1,len(world))
    for t in range(STEPS):
        image = env.view()
        if t==0 and (not torch.equal(first,image) or not torch.equal(world,env.renderer.env)):
            raise ValueError('different rollout start')
        if planner is None:
            local = path[:,t//CADENCE]
        if mode=='replay':
            action = actions[:,t].contiguous()
        elif mode=='linear':
            action = linear(local)
        elif mode=='idle':
            action = env.idle
        else:
            actor.fresh.fill_(t%CONTEXT==0)
            h = actor.decode()
            if mode=='wrong_rgb':
                h = h.roll(len(h)//2,0)
            if planner is not None:
                local = planner(h)
            outputs = net(h,local,phase[t%CADENCE])
            action = Decoder(temp=0.)(outputs)
        # Isolate navigation. Keep jump, crouch and walk. Disable all other
        # buttons identically for model, heuristic and recorded controls.
        action = action.clone()
        action[...,7:] = 0
        env.advance(action)
        pred.append(action)
        pos.append(env.observe()[:,:5].clone())
    position, issued = torch.stack(pos,1),torch.stack(pred,1)
    ticks = env.stats[:,0].long()
    short = ticks<STEPS*4
    if short.any():
        # A low-health player can die in free roam. cs2.c's snapshot zeros
        # dead players. Score a stopped trajectory at its actual terminal
        # pose (from the live stats), without dropping or respawning the lane.
        if not (env.stats[short,5]==1).all():
            raise RuntimeError('simulator stopped without a terminal state')
        print('terminal',mode,torch.where(short)[0].tolist(),ticks[short].tolist())
        stop = (torch.arange(STEPS,device=world.device)+1)*4 >= ticks[:,None]
        position[...,[0,1,3,4]] = torch.where((short[:,None]&stop)[...,None],
                env.stats[:,None,8:12],position[...,[0,1,3,4]])
        issued.flatten(1,2).masked_fill_((torch.arange(STEPS*4,device=world.device)>=ticks[:,None])[...,None],0)
    return position,issued,ticks


def metrics(position,action,reference,donor,correct):
    # Score the original path and the donor's path transported to this origin.
    # Donor paths may be obstructed in the recipient world.
    ran = relative(reference[:,:1],position[:,CADENCE-1::CADENCE])
    def error(ref):
        want = relative(ref[:,:1],ref[:,CADENCE:STEPS+1:CADENCE])
        dist = torch.linalg.vector_norm(ran[...,:2]-want[...,:2],dim=-1)
        yaw = wrap(ran[...,3]-want[...,3]).abs()
        pitch = (ran[...,4]-want[...,4]).abs()
        return dist,yaw,pitch
    dist,yaw,pitch = error(reference)
    alt,ay,_ = error(donor)
    changed = (action[...,:7]!=correct[...,:7]).any(-1)
    different = (action[...,2:4]!=correct[...,2:4]).any(-1)
    diff = (action[...,:2]-correct[...,:2]).abs()
    path = torch.diff(torch.cat((reference[:,:1,:2],position[...,:2]),1),dim=1).norm(dim=-1).sum(1)
    return dict(dist=dist,yaw=yaw,pitch=pitch,donor_dist=alt,donor_yaw=ay,
                changed=changed.float().mean((1,2)),keys=different.float().mean((1,2)),
                first_keys=different[:,0].float().mean(1),first_mouse=diff[:,0].sum(1).mean(1),
                distance=path,turn=action[...,:2].norm(dim=-1).sum((1,2))/4,
                pose=position,issued=action[...,:7])


@torch.no_grad()
def evaluate(root,args):
    torch.manual_seed(6204)
    data = read(root,args.split,smoke=args.smoke)
    n = len(data['names'])
    batch = min(64,n)
    ck = torch.load(root/f'{args.arm}.pt',map_location='cpu',weights_only=True)
    if ck['arm']!=args.arm or n%batch:
        raise ValueError('invalid evaluation')
    net = Executor(args.arm).cuda().eval()
    net.load_state_dict(ck['state'])
    bridge = compile_bridge()
    order = torch.randperm(n,generator=torch.Generator().manual_seed(6204))
    # Shift the entire stream to an anchor from a different series.
    if not args.smoke:
        for i in range(1,n):
            donor = order.roll(i)
            if all(data['names'][a][0]!=data['names'][b][0] for a,b in zip(order.tolist(),donor.tolist())):
                break
        else:
            # A half-split shift in the original, series-grouped index works
            # even if no shift of the random permutation passes.
            donor = (order+n//2)%n
        assert all(data['names'][a][0]!=data['names'][b][0] for a,b in zip(order.tolist(),donor.tolist()))
    else:
        donor = order.roll(1)
    recipe = list(INTERVENTIONS)
    if args.arm=='visual' or args.smoke:
        recipe += ['idle','replay','linear']
    results = {m:[] for m in recipe}
    digests = []
    with Renderer(BUILD/'libm6render.so',ASSET,'de_dust2',batch,backend='optix') as r:
        env = StateArena(r,BUILD/'libm6sim.so')
        env.display = Display(r,WORK,mesh=True)
        env.check_state(6205)
        env.verify(6205)
        actor = Live(env)
        begin = time.monotonic()
        for b,(ids,other) in enumerate(zip(order.split(batch),donor.split(batch))):
            ref,alt = data['pose'][ids],data['pose'][other]
            saved = start(env,bridge,data['init'][ids],6206+b)
            digests.append(hashlib.sha256(saved[0].cpu().numpy().tobytes()).hexdigest())
            paths = interventions(plans(ref),plans(alt),6208+b)
            for mode in recipe:
                pos,act,ticks = rollout(env,actor,net,saved,paths.get(mode,paths['correct']),mode,data['action'][ids])
                if mode=='correct':
                    correct = act
                scores = metrics(pos,act,ref,alt,correct)
                scores['ticks'] = ticks
                if not torch.isfinite(pos).all() or not torch.isfinite(act).all():
                    raise ValueError('invalid trajectory')
                results[mode].append(scores)
            print('batch',b+1,'of',n//batch,round(time.monotonic()-begin,1),'s')
    combined = {}
    for mode, batches in results.items():
        row = {k:torch.cat([r[k] for r in batches]).cpu() for k in batches[0]}
        print(mode,'ADE, FDE, yaw, donor ADE, key change',*[round(float(x.mean()),3) for x in
              (row['dist'],row['dist'][:,-1],row['yaw'],row['donor_dist'],row['keys'])])
        combined[mode] = row
    if args.arm=='visual' and combined['shuffled']['changed'].any():
        raise ValueError('visual control depended on plan')
    write(root/f'{args.split}_{args.arm}.pt',dict(arm=args.arm,index=order,donor=donor,
          digests=digests,results=combined,elapsed=time.monotonic()-begin))
    print('saved',args.split,args.arm)
