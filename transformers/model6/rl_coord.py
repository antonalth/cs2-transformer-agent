"""On-policy PPO for the 6.3 ranked hierarchy in the offline 24-seat simulator."""
import argparse
import copy
from datetime import timedelta
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from .dm_steering import Steering
from .dm_transfer import Transfer
from .executor_data import write
from .rl_dm_cache import environment
from .rl_dm_ppo import rewards, gae, likelihood_ratio
from .rl_dm_routes import load_routes
from .rl_dm_score import make_actor, make_steering
from .rl_encounters import evaluate
from .rl_pilot import ASSET, Renderer
from .rl_suite import digest
from .roam_live import RANK, Filtered
from .round_policy import DECODER, checkpoint_path
from .route_dm import BASE, Hierarchy, SEEDS, WORLDS
from .routes import choose
from .team_env import TEAM_BUILD
from .team_policy import Network
from .decoder import Decoder

SOURCE = Path('/out/roam63a')
NOISE = .15
TEMP = .45


def handoff(path, use, axes):
    # D observes the *sampled* direction and the first planned displacement.
    # No gradients through old actions, no future observations, no map inputs.
    intent = (path[:,0,:3]/100).clamp(-2,2)
    keys = (axes[...,None] == torch.arange(3,device=axes.device)).float().flatten(1)
    return torch.cat((use[:,None], intent, keys),1)*use[:,None]


class Scorer(nn.Module):
    """Update eight route scores and the decision to defer, with proposals fixed."""
    def __init__(self, slow):
        super().__init__()
        self.rank = copy.deepcopy(slow.rank).requires_grad_(True)
        self.context = copy.deepcopy(slow.context).requires_grad_(True)
        self.quality = copy.deepcopy(slow.quality).requires_grad_(True)
        self.delta = slow.delta
        self.register_buffer('templates',slow.templates)
        self.defer = nn.Linear(256,1)
        nn.init.zeros_(self.defer.weight)
        nn.init.zeros_(self.defer.bias)
        self.value = nn.Sequential(nn.LayerNorm(256),nn.Linear(256,2))
        nn.init.zeros_(self.value[-1].weight)
        nn.init.zeros_(self.value[-1].bias)

    def forward(self,h,prior):
        bank = self.templates+self.delta(h).unflatten(-1,(8,20))
        context = self.context(h).unsqueeze(-2).expand(*bank.shape[:-1],64)
        scored = self.quality(torch.cat((context,bank),-1)).squeeze(-1)
        conditional = F.log_softmax((.5*self.rank(h)+scored)/RANK.temp,-1)
        logits = torch.cat((conditional+np.log(.65),self.defer(h)+np.log(.35)),-1)
        post = F.log_softmax(logits,-1)
        return post,self.value(h)


class Learner(nn.Module):
    def __init__(self, stack):
        super().__init__()
        self.route = Scorer(stack.slow)
        self.keys = nn.Linear(512,24)
        # Preserve both movement distributions for each of the four native ticks.
        layer = stack.fast.net.chunk.net[-1]
        with torch.no_grad():
            self.keys.weight.copy_(layer.weight.view(4,15,512)[:,2:8].reshape(24,512))
            self.keys.bias.copy_(layer.bias.view(4,15)[:,2:8].reshape(24))
        self.temporal = stack.base.head.requires_grad_(True)
        if self.temporal.scope is not None:
            self.temporal.scope.requires_grad_(False)
        old = self.temporal.inputs[0]
        self.temporal.inputs[0] = nn.Linear(old.in_features+10,old.out_features)
        with torch.no_grad():
            new = self.temporal.inputs[0]
            new.weight.zero_()
            new.weight[:,:old.in_features].copy_(old.weight)
            new.bias.copy_(old.bias)
        self.eval()

    def forward(self, slow, fast, image, inputs):
        routes, q = self.route(slow,None)
        keys = self.keys(fast).unflatten(-1,(4,2,3))
        mu,v,_ = self.temporal(image,inputs)
        return routes,q,keys,mu,v


class Coordinated(Hierarchy):
    def begin(self, seed, train):
        self.reset(seed)
        self.train = train
        self.moves = []
        self.moves_rng = torch.Generator(device='cuda').manual_seed(seed+80122)
        noise = torch.Generator(device='cuda').manual_seed(seed+5931) if train else None
        self.base.reset_match(noise,NOISE)
        for cache in [*self.actor.cache,*self.cache]:
            cache.zero_()

    def dispatch(self,controls,generator,fresh,confidence,use,axes):
        z = self.fast.features
        logits = self.learner.keys(z).unflatten(-1,(4,2,3))
        if self.train:
            axes = choose(logits,TEMP,self.moves_rng)
            self.moves.append((z,logits,axes))
        else:
            axes = logits.argmax(-1)
        context = handoff(self.path,use,axes[:,0])
        u = self.base(controls,generator,fresh,confidence,route_context=context)
        return u,axes


def normal(a,mask):
    """One mean and variance across ranks, including sparse ownership masks."""
    packed = torch.stack([(a*mask).sum(), (a.square()*mask).sum(), mask.sum()])
    dist.all_reduce(packed)
    mean,second = packed[:2]/packed[2].clamp_min(1)
    return ((a-mean)/(second-mean.square()).clamp_min(.00001).sqrt()).clamp(-5,5)


def targets(reward,death,values,times,mask):
    # Train values and both time scales from the same match outcomes. Each time
    # scale has its own discount, using a life terminal for short-term credit.
    a = torch.from_numpy(gae(reward,death,values.cpu().numpy())).to(values.device)
    return normal(a[times,:,0],mask)+.40*normal(a[times,:,1],mask), (a+values)[times]


def categorical(logp,choice):
    return logp.gather(-1,choice[...,None]).squeeze(-1)


def clipped(delta,adv,mask):
    ratio = delta.clamp(-10,10).exp()
    loss = -torch.minimum(adv*ratio,adv*ratio.clamp(.82,1.18))
    return (loss*mask).sum()/mask.sum().clamp_min(1)


def stacked(rows):
    return tuple(torch.stack(v) for v in zip(*rows))


def update(ddp,opt,stack,profile,source,step):
    reward,death,stats = rewards(source,load_routes(),.09,(.03,.23,.14),1.25)
    with np.load(source) as raw:
        ticks = profile.finish(torch.from_numpy(raw['records'][...,5]).cuda())[0]
        executed = ticks>0
        valid = torch.arange(4,device=ticks.device)<ticks[...,None]
    z,prior,route,oldp,q = stacked(stack.rows)
    hidden,logits,keys = stacked(stack.moves)
    image,x,mu,value,sample,renew = stack.base.trajectory()
    owned = torch.stack(stack.used) & executed
    # The sampled D latent affects a held interval. The movement draw affects
    # one decision. Only count decisions that can affect the simulator.
    renew = renew & executed
    oldkeys = F.log_softmax(logits/TEMP,-1)
    oldk = categorical(oldkeys,keys).sum(-1)
    take = slice(None,None,16)
    if len(z)*16!=len(image):
        raise ValueError('incomplete one-second options')
    ar,qr = targets(reward,death,value,take,torch.ones_like(route,dtype=torch.bool))
    ak,_ = targets(reward,death,value,slice(None),owned)
    ad,vd = targets(reward,death,value,slice(None),renew)
    g = torch.Generator(device='cuda').manual_seed(66341+step)
    metrics = []
    # cuDNN only saves the GRU workspace for backward in training mode.
    ddp.train()
    for epoch in range(3):
        for ids in torch.randperm(WORLDS,device='cuda',generator=g).split(8):
            lp,vp,lk,m,v = ddp(z[:,ids],hidden[:,ids],image[:,ids],x[:,ids])
            lk = F.log_softmax(lk/TEMP,-1)
            dr = categorical(lp,route[:,ids])-oldp[:,ids]
            dk = ((categorical(lk,keys[:,ids]).sum(-1)-oldk[:,ids])*valid[:,ids]).sum(-1)
            dm = likelihood_ratio(m,mu[:,ids],sample[:,ids],NOISE)
            if not metrics:
                err = torch.stack([dr.abs().max(),dk.abs().max(),(m-mu[:,ids]).abs().max(),
                                   (v-value[:,ids]).abs().max(),(vp-q[:,ids]).abs().max()]).detach()
                dist.all_reduce(err,op=dist.ReduceOp.MAX)
                if not torch.isfinite(err).all() or err.max()>.003:
                    raise RuntimeError(f'PPO replay error {err.tolist()}')
            ones = torch.ones_like(dr,dtype=torch.bool)
            policy = (clipped(dr,ar[:,ids],ones)+clipped(dk,ak[:,ids],owned[:,ids])
                      +clipped(dm,ad[:,ids],renew[:,ids]))
            kl = (lp.exp()*(lp-prior[:,ids])).sum(-1).mean()
            critic = F.smooth_l1_loss(v,vd[:,ids])+F.smooth_l1_loss(vp,qr[:,ids])
            loss = policy+.3*critic+.08*kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ddp.parameters(),.8,error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                divergence = torch.stack([((a.exp()-1-a)*mask).sum()/mask.sum().clamp_min(1)
                                          for a,mask in zip((dr,dk,dm),(ones,owned[:,ids],renew[:,ids]))])
                dist.all_reduce(divergence,op=dist.ReduceOp.AVG)
                metrics.append(divergence)
            if divergence.max()>.03:
                break
        if divergence.max()>.03:
            break
    ddp.eval()
    return dict(replay_error=err.tolist(),kl=torch.stack(metrics).mean(0).tolist(),
                updates=len(metrics),kills=int(stats[0]),deaths=int(stats[1]))

def build(root,env):
    name = BASE[RANK.base]
    cfg = argparse.Namespace(**torch.load(checkpoint_path(name),weights_only=True,map_location='cpu',mmap=True)['dm'])
    with torch.no_grad():
        net = Network(name).requires_grad_(False)
        actor = make_actor(net,env.rgb,cfg.local,cfg,record=True)
        decoder = Decoder(temp=cfg.temp,sigma=cfg.sigma,hold=DECODER.hold)
        base = make_steering(actor,decoder,Steering(**cfg.steering),cfg.temporal_head,cfg)
        stack = Coordinated(actor,base,root,'mix',2,None,trial=RANK)
    stack.learner = Learner(stack).cuda()
    stack.router = stack.learner.route
    return stack


def parameters(learner):
    return [dict(params=[p for p in module.parameters() if p.requires_grad],lr=lr)
            for module,lr in [(learner.route,.00042),(learner.keys,.00016),(learner.temporal,.000075)]]


def load_update(learner,path,sources):
    ck = torch.load(path,weights_only=True,map_location='cpu')
    if ck['sources'] != sources or ck['history'][-1]['step'] != int(path.stem):
        raise ValueError('incompatible training inputs or checkpoint step')
    learner.load_state_dict(ck['net'])
    learner.eval()


def run(args,rank):
    root = Path('/out')/args.name
    if rank==0 and not args.controls:
        root.mkdir()
        (root/'train').mkdir()
    dist.barrier()
    torch.manual_seed(6305)
    torch.set_float32_matmul_precision('high')
    with Renderer(TEAM_BUILD/'libeval.so',ASSET,'de_dust2',WORLDS,backend='optix') as r:
        env = environment(r,WORLDS,True,12,True,'normal')
        stack = build(SOURCE,env)
        net = stack.learner
        ddp = DDP(net,device_ids=[rank],broadcast_buffers=False)
        opt = torch.optim.AdamW(parameters(net),weight_decay=.01)
        history = []
        sources = {str(p):digest(p) for p in [checkpoint_path(BASE['D']),SOURCE/'long.pt',SOURCE/'carry.pt']}
        start = time.monotonic()

        def sample(seed,dest,train):
            stack.begin(seed,train)
            profile = Transfer(env,1+(seed%4),4,seed,'both')
            stats = evaluate(env,stack.actor,seed,dest,str(seed),duration=60,trace=True,camera_trace=True,
                             steering=Filtered(stack,stack.base,RANK,seed),transfer=profile)
            info = dict(seed=seed, kills=stats['kills'],deaths=stats['deaths'],
                        route_usage=float(torch.stack(stack.used).float().mean()),
                        selection=float((stacked(stack.rows)[2]!=8).float().mean()))
            np.savez_compressed(dest/f'{seed}-handoff.npz',used=torch.stack(stack.used).cpu().numpy(),
                                options=stacked(stack.rows)[2].cpu().numpy())
            if train:
                info.update(update(ddp,opt,stack,profile,dest/f'{seed}.npz',step))
            reports = [None]*4
            dist.all_gather_object(reports,info)
            return reports

        def test(step,suffix=''):
            dest = root/f'matches_step{step}{suffix}'
            if rank==0:
                dest.mkdir()
            dist.barrier()
            reports = sample(SEEDS[rank],dest,False)
            if step==0 and not suffix:
                ref = SOURCE/'matches_rank'/f'{SEEDS[rank]}.npz'
                with np.load(ref) as a, np.load(dest/ref.name) as b:
                    for key in a.files:
                        np.testing.assert_array_equal(a[key],b[key],err_msg=key)
            dist.barrier()
            if rank==0:
                (dest/'progress.json').write_text(json.dumps(reports,indent=2))
                print('TEST',step,json.dumps(reports))

        if args.controls:
            # A paired intervention, with the same gate, keys, and contact policy.
            stack.camera_fraction = 0.
            test(0,'_move')
            load_update(net,root/f'{args.steps}.pt',sources)
            test(args.steps,'_move')
            # Keep all learned parameters except the binary deferral logit.
            stack.camera_fraction = Hierarchy.camera_fraction
            with torch.no_grad():
                net.route.defer.weight.zero_()
                net.route.defer.bias.zero_()
            test(args.steps,'_fixed')
            return
        if args.check_initial:
            test(0)
        for step in range(1,args.steps+1):
            reports = sample(1663020+4*step+rank,root/'train',True)
            if rank==0:
                history.append(dict(step=step,seconds=time.monotonic()-start,rank=reports,
                                    decisions=step*4*WORLDS*960))
                write(root/f'{step}.pt',dict(net=net.state_dict(),optimizer=opt.state_dict(),
                                            args=vars(args),history=history,sources=sources))
                print('TRAIN',json.dumps(history[-1],allow_nan=False))
                (root/'progress.json').write_text(json.dumps(history,indent=2,allow_nan=False))
            dist.barrier()
            if step in args.evaluate or step==args.steps:
                test(step)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--steps',type=int,default=6)
    p.add_argument('--evaluate',type=int,nargs='*',default=[3])
    p.add_argument('--check-initial',action='store_true')
    p.add_argument('--controls',action='store_true',help='Test D camera and fixed 65 percent route selection')
    args = p.parse_args()
    if not args.name.isidentifier() or args.steps<1:
        p.error('supply a fresh output name and a positive step count')
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl',timeout=timedelta(minutes=4),device_id=torch.device('cuda',rank))
    try:
        if dist.get_world_size()!=4 or dist.get_rank()!=rank:
            raise RuntimeError('expected one local process per GPU')
        with torch.cuda.stream(torch.cuda.Stream()):
            run(args,rank)
    finally:
        dist.destroy_process_group()
