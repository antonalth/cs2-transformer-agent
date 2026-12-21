"""Hierarchical solo FFA. PPO chooses a whole BC route or defers to the incumbent."""
import argparse
import json
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .decoder import Decoder
from .dm_steering import Steering
from .dm_transfer import Transfer
from .executor_data import CADENCE, backbone, write
from .fast import capture
from .rl_dm_cache import environment
from .rl_dm_ppo import rewards
from .rl_dm_routes import load_routes
from .rl_dm_score import make_actor, make_steering
from .rl_encounters import evaluate
from .rl_pilot import ASSET, Renderer
from .round_policy import DECODER, checkpoint_path
from .routes import choose, continuation, decode, select, overlap_cost
from .route_eval import restore
from .slow import SOURCE, stream_token
from .slow_eval import head
from .team_env import TEAM_BUILD
from .team_policy import Network

BASE = {'parent':'dm134_both/20','C':'dm135_c/20','D':'dm135_d/20','score':'dm108_m20/53',
        'travel':'dm125_finish/55','B':'dm135_b/20'}
TRIALS = {'bins1':('bins',2),'mix1':('mix',2),'fine1':('fine',2),'fine2':('fine',4),
          'mean1':('mean',2),'mean2':('mean',4)}
PPO_TRIALS = ('bins1','mix1','fine1','fine2')
ABLATIONS = {f'{method}_{arm}': (method,arm) for arm in ('mix1','fine2') for method in ('mode','gate')}
WORLDS = 32
ROUNDS = 10
SEEDS = (1630711,1630712,1630713,1630714)


class Router(nn.Module):
    """Residual categorical policy. Last option retains the original navigation."""
    def __init__(self,k):
        super().__init__()
        self.body = nn.Sequential(nn.LayerNorm(256),nn.Linear(256,128),nn.Tanh())
        self.actor = nn.Linear(128,k+1)
        self.value = nn.Linear(128,1)
        nn.init.zeros_(self.actor.weight)
        nn.init.zeros_(self.actor.bias)
        nn.init.zeros_(self.value.weight)
        nn.init.zeros_(self.value.bias)

    def forward(self,h,prior):
        z = self.body(h)
        return F.log_softmax(prior+self.actor(z),-1),self.value(z).squeeze(-1)


def option_prior(logits,temperature=.85):
    # A full categorical route sample, with 35% probability on the old policy.
    return torch.cat((F.log_softmax(logits/temperature,-1)+np.log(.65),
                      torch.full_like(logits[...,:1],np.log(.35))),-1)


def handoff_prior(logits,bank,trial,chosen,previous,cancel):
    """Keep the original marginal participation rate and reset on every life."""
    if trial.join:
        delta = overlap_cost(previous,bank,trial.period)
        logits = logits-trial.join*delta*(chosen&~cancel)[:,None]
    mass = .65+trial.stay*(chosen.float()-.65)
    mass = mass.masked_fill(cancel,.65)[:,None]
    return torch.cat((F.log_softmax(logits/trial.temp,-1)+mass.log(),torch.log1p(-mass)),-1)


def option_draw(logp,prior,rng,method=None):
    """Keep the PPO probability of deferral, varying only the conditional route choice."""
    if method=='gate':
        mass = logp[:,:-1].logsumexp(-1,keepdim=True)
        routes = mass+F.log_softmax(prior[:,:-1],-1)
        logp = torch.cat((routes,logp[:,-1:]),-1)
    action = choose(logp,1.,rng)
    if method=='mode':
        action = torch.where(action==logp.size(1)-1,action,logp[:,:-1].argmax(-1))
    return action


@torch.no_grad()
def routing_changes(router,rows):
    """Split the on-state KL into choosing to defer and choosing a particular route."""
    h,prior = [torch.cat(parts) for parts in list(zip(*rows))[:2]]
    post,_ = router(h,prior)
    def split(logp):
        routes = logp[:,:-1]
        mass = routes.logsumexp(1,keepdim=True)
        return torch.cat((mass,logp[:,-1:]),1),routes-mass
    gate,a = split(post)
    original,b = split(prior)
    defer = (gate.exp()*(gate-original)).sum(-1)
    action = (a.exp()*(a-b)).sum(-1)*gate[:,0].exp()
    full = (post.exp()*(post-prior)).sum(-1)
    torch.testing.assert_close(full,defer+action,atol=.00001,rtol=.0001)
    return dict(gate_kl=float(defer.mean()),route_kl=float(action.mean()),
                conditional_tv=float(.5*(a.exp()-b.exp()).abs().sum(1).mean()),
                different_top=float((a.argmax(1)!=b.argmax(1)).float().mean()))


def credit(reward,value,seconds):
    """Aggregate individual game decisions into semi-Markov option rewards."""
    span = seconds*16
    if len(reward)!=len(value)*span:
        raise ValueError('incomplete option')
    discount = .97**(1/16)
    powers = discount**torch.arange(span,device=reward.device)
    totals = (reward.unflatten(0,(-1,span))*powers[None,:,None]).sum(1)
    # Match reward carries through respawns, but pending routes never do.
    gamma = discount**span
    adv = totals-value
    adv[:-1] += gamma*value[1:]
    for i in range(len(adv)-2,-1,-1):
        adv[i] += gamma*(.94**seconds)*adv[i+1]
    return adv


def optimize(net,opt,rows,reward,seconds,rng):
    h,prior,action,old,value = [torch.stack(t) for t in zip(*rows)]
    adv = credit(reward,value,seconds)
    target = (adv+value).flatten()
    adv = ((adv-adv.mean())/adv.std().clamp_min(.001)).flatten()
    old = old.flatten()
    h,prior,action = h.flatten(0,1),prior.flatten(0,1),action.flatten()
    history = []
    for _ in range(4):
        for ids in torch.randperm(len(old),device=h.device,generator=rng).split(256):
            logp,v = net(h[ids],prior[ids])
            delta = logp.gather(1,action[ids,None]).squeeze(1)-old[ids]
            if not history and float(delta.detach().abs().max())>.0005:
                raise RuntimeError('option probability replay mismatch')
            ratio = delta.exp()
            approx = (ratio-1-delta).mean()
            if float(approx.detach())>.025:
                return history
            pg = -torch.minimum(ratio*adv[ids],ratio.clamp(.82,1.18)*adv[ids]).mean()
            kl = (logp.exp()*(logp-prior[ids])).sum(-1).mean()
            loss = pg+.35*F.smooth_l1_loss(v,target[ids])+.08*kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            history.append((float(kl.detach()),float(approx.detach())))
    return history


class Hierarchy:
    # Zero lets the incumbent keep the entire camera trajectory during a route.
    camera_fraction = .65

    def __init__(self,actor,base,root,family,commit,router,method=None,trial=None):
        self.actor,self.base,self.commit,self.router = actor,base,commit,router
        self.method = method
        self.trial = trial
        if trial is None:
            self.slow = restore(root,family)
            self.fast = head(root.parent/SOURCE,'hybridbias').requires_grad_(False)
        else:
            from .roam_live import Execution,planner
            self.slow = planner(root,trial.plan)
            self.fast = Execution(root,trial.executor)
        self.bc = backbone()
        self.n = len(actor.rgb)
        self.cache = self.bc.new_cache(self.n,torch.bfloat16)
        # Reuse the champion's frozen ViT patches and screen motion. The planner
        # gets the same one-second BC transformer as during pretraining.
        self.patches = torch.zeros(self.n,300,384,device='cuda',dtype=torch.bfloat16)
        self.motion = torch.zeros(self.n,1,440,device='cuda')
        self.fresh = torch.ones(self.n,device='cuda',dtype=torch.bool)
        self.phase = torch.arange(CADENCE,device='cuda')[:,None].expand(-1,self.n)
        for _ in range(4):
            self.feature()
        self.encode = capture(self.feature)

    def feature(self):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h = self.bc.observe(self.patches[:,None],None,None,cache=self.cache,
                                reset=self.fresh,motion=self.motion)
        return h[:,0].bfloat16().float()

    def reset(self,seed):
        if self.trial is not None:
            self.fast.reset()
        self.rng = torch.Generator(device='cuda').manual_seed(seed+82431)
        self.steps = 0
        self.history,self.rows = [],[]
        self.state = None
        self.cancel = torch.zeros_like(self.fresh)
        self.used = []

    def __call__(self,controls,generator,fresh,confidence):
        phase = self.steps%CADENCE
        age = (self.steps//CADENCE)%self.commit
        self.fresh.copy_(fresh | (self.steps%16==0))
        p,flow = self.actor.extra[:2]
        self.patches.copy_(p)
        self.motion[:,0].copy_(flow.masked_fill(self.fresh[:,None],0))
        h = self.encode()
        self.cancel |= fresh
        if phase==0:
            x = stream_token(h,self.history)
            x[:,512:].masked_fill_(self.cancel[:,None],0.)
            if self.state is not None:
                self.state.masked_fill_(self.cancel[None,:,None],0.)
            logits,bank,hidden,self.state = self.slow(x[:,None],self.state)
            self.history.clear()
            if age==0:
                if self.steps and self.trial is not None and (self.trial.join or self.trial.stay):
                    prior = handoff_prior(logits[:,0],bank[:,0],self.trial,self.chosen,self.route,self.cancel)
                else:
                    prior = option_prior(logits[:,0],self.trial.temp if self.trial is not None else .85)
                z = hidden[:,0]
                logp,v = self.router(z,prior)
                action = option_draw(logp,prior,self.rng,self.method)
                self.rows.append((z,prior,action,logp.gather(1,action[:,None])[:,0],v))
                self.chosen = action!=self.slow.k
                self.route = decode(select(bank[:,0],action.clamp_max(self.slow.k-1)))
                self.cancel.zero_()
            self.path = continuation(self.route,age)
        self.history.append(h.clone())
        if self.trial is None:
            predicted = self.fast(h,self.path,self.phase[phase])
        else:
            predicted = self.fast(h,self.path,self.phase[phase],fresh)
        use = self.chosen & ~self.cancel & (confidence<=self.actor.threshold)
        self.used.append(use)
        axes = torch.stack([x.argmax(-1) for x in predicted[1:3]],-1)
        original,axes = self.dispatch(controls,generator,fresh,confidence,use,axes)
        # Replace navigation only, retaining the incumbent's other controls.
        u = original.clone()
        u[...,2:4] = torch.where(use[:,None,None],axes,u[...,2:4])
        camera = torch.lerp(original[...,:2],predicted[0],self.camera_fraction)
        u[...,:2] = torch.where(use[:,None,None],camera,u[...,:2])
        self.base.previous = u
        self.steps += 1
        return u

    def dispatch(self,controls,generator,fresh,confidence,use,axes):
        return self.base(controls,generator,fresh,confidence), axes


def run(root,args,*,capture=None,video_dir=None):
    train = args.stage=='plan_ppo'
    if capture is not None and (args.stage!='roam_dm' or video_dir is None):
        raise ValueError('capture requires a separate roam evaluation directory')
    method,branch = ABLATIONS.get(args.arm,(None,args.arm.removeprefix('bc_').removeprefix('half_')))
    baseline = branch in BASE
    if train and (baseline or branch!=args.arm):
        raise ValueError('invalid training arm')
    name = BASE[branch] if baseline else BASE['D']
    trial = None
    if args.stage=='roam_dm':
        from .roam_live import DM_TRIALS,Filtered
        trial = DM_TRIALS[args.arm]
        baseline = not trial.plan
        name = BASE[trial.base]
    dest = root/('train_'+args.arm if train else 'matches_'+args.arm)
    if capture is not None:
        dest = video_dir
    dest.mkdir(exist_ok=False)
    cfg = argparse.Namespace(**torch.load(checkpoint_path(name),map_location='cpu',
                                          weights_only=True,mmap=True)['dm'])
    torch.manual_seed(6305)
    net = Network(name).requires_grad_(False)
    decoder = Decoder(temp=cfg.temp,sigma=cfg.sigma,hold=DECODER.hold)
    with Renderer(TEAM_BUILD/'libeval.so',ASSET,'de_dust2',WORLDS,backend='optix') as r:
        env = environment(r,WORLDS,True,12,True,'normal')
        with torch.no_grad():
            actor = make_actor(net,env.rgb,cfg.local,cfg,record=True)
            base = make_steering(actor,decoder,Steering(**cfg.steering),cfg.temporal_head,cfg)
        steer = base
        if not baseline:
            family,commit = TRIALS[branch] if trial is None else ('mix',trial.period)
            from .routes import FAMILIES
            router = Router(FAMILIES[family]).cuda()
            if trial is None and not train and not args.arm.startswith('bc_'):
                half = args.arm.startswith('half_')
                file = ('half_' if half else 'ppo_')+branch+'.pt'
                state = torch.load(root/file,map_location='cpu',weights_only=True)
                if state['arm']!=branch or len(state['history'])!=(ROUNDS//2 if half else ROUNDS):
                    raise ValueError('incomplete PPO stage')
                router.load_state_dict(state['state'])
            with torch.no_grad():
                steer = Hierarchy(actor,base,root,family,commit,router,method,trial)
        if train:
            opt = torch.optim.AdamW(router.parameters(),lr=.00065,weight_decay=.01)
            rng = torch.Generator(device='cuda').manual_seed(7654)
            support = load_routes()
        start = time.monotonic()
        history = []
        seeds = range(1630001,1630001+ROUNDS) if train else SEEDS
        if capture is not None:
            seeds = seeds[:1]
        for step,seed in enumerate(seeds,1):
            for value in actor.cache:
                value.zero_()
            base.reset_match()
            if not baseline:
                steer.reset(seed)
            # Same private simulator profile and one of four gear blocks per seed.
            profile = Transfer(env,1+(seed%4),4,seed,'both')
            tag = str(seed)
            evaluate(env,actor,seed,dest,tag,duration=60,trace=True,camera_trace=True,capture=capture,
                     steering=steer if trial is None else Filtered(steer,base,trial,seed),transfer=profile)
            stats = dict(seed=seed,step=step,elapsed=time.monotonic()-start)
            if not baseline:
                stats.update(route_usage=float(torch.stack(steer.used).float().mean()),
                             selection=float(torch.stack([x[2]!=steer.slow.k for x in steer.rows]).float().mean()))
                if not train and method is None:
                    stats.update(routing_changes(router,steer.rows))
            if train:
                rew,death,info = rewards(dest/f'{tag}.npz',support,.09,(.03,.23,.14),1.25)
                updates = optimize(router,opt,steer.rows,torch.from_numpy(rew.sum(-1)).cuda(),commit//2,rng)
                stats.update(kills=int(info[0]),deaths=int(info[1]),updates=len(updates),
                             kl=float(np.mean([x[0] for x in updates])))
            history.append(stats)
            print(json.dumps(stats,allow_nan=False))
            (dest/'progress.json').write_text(json.dumps(history,indent=2,allow_nan=False))
            if train:
                checkpoint = dict(state=router.state_dict(),arm=branch,history=history)
                if step==ROUNDS//2:
                    write(root/f'half_{branch}.pt',checkpoint)
                write(root/f'ppo_{branch}.pt',checkpoint)
    print('saved',args.stage,args.arm)
