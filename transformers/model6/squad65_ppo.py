"""On-policy updates on alternating team deathmatch and persistent round batches."""
import json
import torch
import torch.nn.functional as F

from .executor_data import write
from .rl_coord import clipped
from .single_ppo import ratios
from .squad65 import mean, supervised
from .squad65_play import play


def returns(trace, value):
    used = trace[...,12]>0
    deaths = trace[...,11]
    own = trace[...,10] - .65*deaths + .003*trace[...,8].clamp(0,100)
    # Discount team outcomes through the entire episode, even across a death.
    # No critic bootstrap at a terminal. Every batch contains complete matches.
    team = own.mean(1) + 2*trace[:,0,:,14]
    t = torch.arange(team.size(-1),device=team.device)
    discount = .999**t
    long = (team*discount).flip(-1).cumsum(-1).flip(-1)/discount
    short = torch.empty_like(own)
    score = 0.
    for i in reversed(range(own.size(-1))):
        score = own[...,i]+.97*(1-deaths[...,i])*score
        short[...,i] = score
    target = torch.stack((short,long[:,None].expand_as(short)),-1)
    pooled = (value[...,1]*used).sum(1)/used.sum(1).clamp_min(1)
    def norm(a):
        centered = a-mean(a,used)
        return centered/(mean(centered.square(),used)+1e-6).sqrt()
    adv = norm(short-value[...,0])+.6*norm((long-pooled)[:,None])
    return target,adv


def update(net,opt,buf,trace,demos,step):
    net.train()
    x,live,fresh,old,value,sample = buf
    tick = trace[...,12]
    if not torch.equal(tick>0,live):
        raise RuntimeError('action ownership mismatch')
    valid = torch.arange(4,device=tick.device)<tick[...,None]
    target,adv = returns(trace,value)
    batches = torch.Generator(device='cuda').manual_seed(656500+step)
    metrics = []
    for _ in range(3):
        for ids in torch.randperm(len(x),generator=batches,device='cuda').split(3):
            p,v,_ = net(x[ids],live[ids],fresh[ids])
            change,dist = ratios(p,old[ids],sample[ids],valid[ids])
            mask = live[ids]
            kl = mean(dist,mask)
            if not metrics:
                error = torch.stack(((p-old[ids]).abs().max(),(v-value[ids]).abs().max(),
                                     change.abs().max(),dist.max())).detach()
                if not torch.isfinite(error).all() or (error>error.new_tensor([.003,.003,.003,.0001])).any():
                    raise RuntimeError(f'replay mismatch {error.tolist()}')
            if kl>.025:
                break
            pol = clipped(change,adv[ids],mask)
            predicted = (v[...,1]*mask).sum(1)/mask.sum(1).clamp_min(1)
            shared = F.smooth_l1_loss(predicted,target[ids,0,:,1],reduction='none')
            personal = F.smooth_l1_loss(v[...,0],target[ids,...,0],reduction='none')
            critic = mean(personal,mask)+mean(shared,mask.any(1))
            idx = torch.randint(demos.n,(3,),device='cuda',generator=batches)
            bc,aux,_ = supervised(net,demos[idx])
            loss = pol+.3*critic+.08*(bc+.35*aux)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),.8,error_if_nonfinite=True)
            opt.step()
            metrics.append(torch.stack([kl,pol,critic,bc]).detach())
        if kl>.025:
            break
    if not metrics:
        raise RuntimeError('no updates')
    return dict(updates=len(metrics),replay=error.tolist(),last_kl=float(kl.detach()),
                **dict(zip(('kl','policy','critic','bc'),torch.stack(metrics).mean(0).tolist())))


def fit_rl(net,eye,hud,dm,rd,demos,args,root):
    groups = []
    for key,layer in net.named_children():
        lr = {'value':.0005,'forecast':.0001,'slow':.000012,
              'exchange':.00003,'merge':.00003,'adapter':.000012,
              'planner':.000012,'peer':.0001}.get(key,.000004)
        groups.append(dict(name=key,params=list(layer.parameters()),lr=lr))
    opt = torch.optim.AdamW(groups,weight_decay=.01)
    history = []
    for i in range(args.steps):
        kind = 'mixed' if i%2 else 'dm'
        data,_,rollout,row = play(dm if kind=='dm' else rd,eye,hud,net,kind,651000+i,
                                  train=True,smoke=args.smoke)
        row.update(update(net,opt,rollout,data,demos,i))
        del rollout,data
        history.append(row)
        name = 'debug' if args.smoke else 'ppo'
        write(root/f'{name}.pt',dict(net=net.state_dict(),arm=net.arm,step=i+1,
                                    optimizer=opt.state_dict(),history=history))
        (root/f'{name}.json').write_text(json.dumps(history,indent=2,allow_nan=False))
        print(net.arm,'PPO',i+1,row,flush=True)
