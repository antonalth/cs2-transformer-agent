"""Recompute both recurrent plans and native action likelihoods under PPO."""
import numpy as np
import torch
from torch import nn
import torch.distributed as dist
import torch.nn.functional as F

from .decoder import logp,kl
from .rl_coord import clipped,targets
from .rl_dm_ppo import rewards
from .rl_dm_routes import load_routes
from .single import CHANNELS, demo_input, imitation, weights
from .single_live import TRAIN


class Joint(nn.Module):
    def __init__(self,model):
        super().__init__()
        self.model = model

    def forward(self,h,local,fresh,demos):
        p,v,_ = self.model(h,local,fresh)
        y = demos[0]
        bc,aux = imitation(self.model(y,demo_input(y)),*demos[1:])
        return p,v,bc,aux


def optimizer(net):
    # Small changes to the common mean can move all eight camera coordinates.
    groups = []
    for name,m in net.named_children():
        lr = {'slow':.000012,'forecast':.0001,'value':.0005}.get(name,.000004)
        groups.append(dict(name=name,params=list(m.parameters()),lr=lr))
    return torch.optim.AdamW(groups,weight_decay=.01)


def ratios(params,old,raw,valid):
    p,q = (z.split(CHANNELS,-1) for z in (params,old))
    scales = TRAIN.sigma,TRAIN.temp,TRAIN.hold
    change = logp(p,raw,*scales)-logp(q,raw,*scales)
    divergence = kl(q,p,*scales)
    return (change*valid).sum(-1),(divergence*valid).sum(-1)


def update(ddp,opt,rollout,profile,path,data,step):
    reward,death,_ = rewards(path,load_routes(),.09,(.03,.23,.14),1.25)
    with np.load(path) as raw:
        ticks = profile.finish(torch.from_numpy(raw['records'][...,5]).cuda())[0]
    h,x,fresh,old,value,draw = [torch.stack(col,1) for col in zip(*rollout.rows)]
    rollout.rows.clear()
    mask = ticks>0
    adv,goal = targets(reward,death,value.transpose(0,1),slice(None),mask)
    valid = torch.arange(4,device=h.device)<ticks.T[...,None]
    batches = torch.Generator(device='cuda').manual_seed(1642660+step*4+dist.get_rank())
    stats = []
    ddp.train()
    w,a = weights(ddp.module.model.arm)
    for _ in range(3):
        for ids in torch.randperm(len(h),generator=batches,device='cuda').split(8):
            idx = torch.randint(len(data[0]),(4,),device='cuda',generator=batches)
            demos = tuple(b[idx] for b in data)
            p,v,bc,aux = ddp(h[ids],x[ids],fresh[ids],demos)
            ratio,distance = ratios(p,old[ids],draw[ids],valid[ids])
            if not stats:
                err = torch.stack([(p-old[ids]).abs().max(),(v-value[ids]).abs().max(),
                                   ratio.abs().max(),distance.mean(),distance.max()]).detach()
                dist.all_reduce(err,op=dist.ReduceOp.MAX)
                # The sum of log probabilities includes eight Gaussian draws.
                # Check raw outputs, the sampled log ratio and the *distribution*
                # separately. Also bound the worst single-decision KL.
                limits = err.new_tensor([.003,.003,.003,.00001,.0001])
                if not torch.isfinite(err).all() or (err>limits).any():
                    raise RuntimeError(f'online/replay mismatch {err.tolist()}')
            executed = mask.T[ids]
            policy = clipped(ratio,adv.T[ids],executed)
            critic = F.smooth_l1_loss(v,goal.transpose(0,1)[ids])
            # Gradients through the same continuous message from both objectives.
            loss = policy+.3*critic+.06*(w*bc+a*aux)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            with torch.no_grad():
                d = distance.sum()/executed.sum().clamp_min(1)
                clip = (((ratio.exp()-1).abs()>.18)&executed).sum()/executed.sum().clamp_min(1)
                norm = nn.utils.clip_grad_norm_(ddp.parameters(),.8,error_if_nonfinite=True)
                row = torch.stack((d,clip,critic,bc,aux,norm))
                dist.all_reduce(row,op=dist.ReduceOp.AVG)
                if not torch.isfinite(row).all():
                    raise RuntimeError('invalid PPO statistics')
                if row[0]>.025:
                    break
                opt.step()
                stats.append(row)
        if row[0]>.025:
            break
    ddp.eval()
    return dict(updates=len(stats),replay_error=err.tolist(),last_kl=float(row[0]),
                **dict(zip(('kl','clip','critic','bc','aux','norm'),torch.stack(stats).mean(0).tolist())))
