"""One on-policy curriculum, warm-started only from this run's supervised weights."""
import time

import numpy as np
import torch
from torch import nn
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from .executor_data import ASSET, Renderer, write
from .rl_squad67 import report
from .round_env import load_scenes
from .single_ppo import ratios
from .slow_report import load
from .squad65 import mean
from .squad65_hud import TeamHUD
from .squad69 import Model, LARGE
from .squad69_long import visual
from .squad69_rollout import RolloutCamera, rollout
from .squad69_stream import WORLD, SEED, Frozen
from .squad69_style import adjustment, demo_histograms
from .team_env import TEAM_BUILD, TeamWorlds

M = 1_000_000
BUDGET = ({'ffa':20*M},{'tdm':10*M},{'round':10*M,'tdm':5*M,'ffa':5*M})


def choose(counts,short=False):
    for stage,budget in enumerate(BUDGET):
        used = counts[stage]
        todo = [m for m in budget if used[m]<(1 if short else budget[m])]
        if todo:
            return stage,min(todo,key=lambda m:used[m]/budget[m])
    return None


def returns(trace,value,style,mode,*,individual_gamma=.97,team_gamma=.999):
    live = trace[...,12]>0
    deaths = trace[...,11]
    combat = trace[...,10]-.65*deaths+.003*trace[...,8].clamp(0,100)
    own = combat*{'ffa':1.,'tdm':.5,'round':0.}[mode]+style
    team = combat.mean(1)*{'ffa':0.,'tdm':.5,'round':1.}[mode]
    if mode=='round':
        team = team+2*trace[:,0,:,14]
    discount = team_gamma**torch.arange(team.size(-1),device=team.device)
    shared = (team*discount).flip(-1).cumsum(-1).flip(-1)/discount
    short = torch.empty_like(own)
    score = 0.
    for i in reversed(range(own.size(-1))):
        score = own[...,i]+individual_gamma*(1-deaths[...,i])*score
        short[...,i] = score
    adv = short-value[...,0]
    if mode!='ffa':
        pooled = (value[...,1]*live).sum(1)/live.sum(1).clamp_min(1)
        adv = adv+(shared-pooled)[:,None]
    centered = adv-mean(adv,live)
    return short,shared,centered/(mean(centered.square(),live)+1e-6).sqrt()


class Update(nn.Module):
    def __init__(self,net):
        super().__init__()
        self.net = net

    def forward(self,inputs,trace,old,raw,short,shared,adv):
        p,v,_,_ = visual(self.net,inputs,tile=192 if self.net.arm==LARGE and trace.size(2)>960 else 384)
        s = trace.size(1)
        p,v = p[:,:s],v[:,:s]
        ticks = trace[...,12]
        live = ticks>0
        mask = torch.arange(4,device=ticks.device)<ticks[...,None]
        delta,distance = ratios(p,old,raw,mask)
        ratio = delta.clamp(-10,10).exp()
        actor = -mean(torch.minimum(adv*ratio,adv*ratio.clamp(.8,1.2)),live)
        critic = mean(F.smooth_l1_loss(v[...,0],short,reduction='none'),live)
        if s>1:
            pooled = (v[...,1]*live).sum(1)/live.sum(1).clamp_min(1)
            critic = .5*(critic+mean(F.smooth_l1_loss(pooled,shared,reduction='none'),live.any(1)))
        info = torch.stack((mean(distance,live),actor,critic,mean((p-old).abs().mean((-1,-2)),live)))
        return actor+.3*critic,info.detach()


def update(ddp,opt,memory,trace,batch,style,mode,seed,rate):
    ddp.train()
    old,value,raw,_ = batch
    short,shared,adv = returns(trace,value,style,mode)
    rng = torch.Generator(device='cuda').manual_seed(seed)
    metrics = []
    for group in opt.param_groups:
        group['lr'] = group['base']*rate
    for _ in range(3):
        for ids in torch.randperm(len(trace),device='cuda',generator=rng).split(5 if mode=='ffa' else 1):
            part = trace[ids]
            opt.zero_grad(set_to_none=True)
            loss,stats = ddp(memory.inputs(ids,part),part,old[ids],raw[ids],short[ids],shared[ids],adv[ids])
            loss.backward()
            dist.all_reduce(stats)
            stats /= WORLD
            kl = stats[0].item()
            if not torch.isfinite(stats).all():
                raise RuntimeError('invalid PPO likelihoods')
            if not metrics and kl>.025:
                raise RuntimeError(f'on-policy replay diverged {stats.tolist()}')
            if kl>.025:
                break
            torch.nn.utils.clip_grad_norm_(ddp.parameters(),.8,error_if_nonfinite=True)
            opt.step()
            metrics.append(stats)
        if kl>.025:
            break
    factor = .5 if kl>.025 else 1.1 if kl<.012 else 1.
    result = dict(updates=len(metrics),first_kl=metrics[0][0].item(),last_kl=kl,lr_scale=rate,
                  **dict(zip(('kl','actor','critic','mean_change'),torch.stack(metrics).mean(0).tolist())))
    return min(1.,max(.001,rate*factor)),result


def worlds(renderer,bank,mode,n,easy=False):
    if mode=='round':
        return TeamWorlds(renderer,bank,n,inplace=True)
    solo = mode=='ffa'
    return TeamWorlds(renderer,bank,n,dm=True,seats=12 if solo else 5,ffa=solo,solo=solo,
                      spacing=600 if easy else 800,reaction=44 if easy else 12,inplace=True)


@torch.no_grad()
def ffa_eval(root,tag,renderer,bank,net,front,rank,smoke):
    n = 2 if smoke else 12
    env = worlds(renderer,bank,'ffa',n)
    eye = RolloutCamera(env,net,front.vision)
    trace,_,_,initial = rollout(env,eye,net,None,'ffa',696003+10*rank,smoke,evaluate=True)
    scores = env.scan()[:,:env.participants,9]
    me = scores.gather(1,env.ids())
    place = 1+(scores>me).sum(1)
    first = (place==1)&((scores==me).sum(1)==1)
    folder = root/'matches'
    folder.mkdir(exist_ok=True)
    path = folder/f'start_ffa_{rank}.npy'
    if path.exists():
        np.testing.assert_array_equal(np.load(path),initial.cpu().numpy())
    else:
        np.save(path,initial.cpu().numpy())
    np.savez_compressed(folder/f'{tag}_ffa_{rank}.npz',trace=trace.cpu().numpy(),
                        start=initial.cpu().numpy(),scores=scores.cpu().numpy())
    totals = torch.stack((trace[...,10].sum(),trace[...,11].sum(),place.sum(),first.sum(),
                          trace[...,8].sum(),trace[...,12].sum()/64))
    dist.all_reduce(totals)
    k,d,r,w,damage,sec = totals.tolist()
    report(root,'benchmark',tag=tag,mode='ffa',worlds=n*WORLD,kills=int(k),deaths=int(d),
           kd=k/max(d,1),mean_rank=r/(n*WORLD),outright_first=int(w),damage_min=60*damage/max(sec,1))


def train_rl(args,root,rank,rows,version,benchmark):
    short = args.smoke or bool(args.pilot)
    arm = LARGE if args.large else 'G'
    net = Model(arm).cuda()
    groups = []
    for name,layer in net.named_children():
        lr = .0003 if name=='value' else .00001 if name in ('trunk','image','read') else .00005
        if arm==LARGE and name in ('planner','slow','detail'):
            lr = .000005
        groups.append(dict(name=name,params=list(layer.parameters()),lr=lr,base=lr))
    opt = torch.optim.AdamW(groups,weight_decay=.01,fused=True)
    latest = root/('rl_timing.pt' if args.pilot else 'rl_smoke.pt' if short else 'rl_latest.pt')
    if latest.exists() and not args.resume:
        raise FileExistsError(latest)
    resume = latest.exists()
    saved = load(latest if resume else root/'bc_complete.pt')
    if (saved['arm']!=arm or saved['index']!=version or saved['seed']!=SEED
            or (not short and not saved.get('full'))):
        raise ValueError('incompatible training inputs')
    net.load_state_dict(saved['net'])
    counts = [{m:0 for m in budget} for budget in BUDGET]
    recent,step,rate,pending = {},0,(.025 if arm==LARGE else .1),None
    if resume:
        opt.load_state_dict(saved['optimizer'])
        counts,step,rate,pending = (saved[k] for k in ('counts','step','rate','pending'))
        recent = {k:v.cuda() for k,v in saved['recent'].items()}
    elif saved['seen']!=saved['total'] or saved['remaining']:
        raise ValueError('incomplete supervised pass')
    del saved
    ddp = DDP(Update(net),device_ids=[rank],gradient_as_bucket_view=True,find_unused_parameters=True)
    front = Frozen()
    hud = TeamHUD('cuda')
    bank = load_scenes()
    human = demo_histograms(rows,rank,short)
    def save(path):
        if rank==0:
            write(path,dict(net=net.state_dict(),optimizer=opt.state_dict(),arm=arm,step=step,counts=counts,
                            index=version,seed=SEED,full=not short,rate=rate,recent=recent,pending=pending))
    report(root,'rl_start',step=step,counts=counts,short=short,hist=[int(h.sum()) for h in human.values()])
    with Renderer(TEAM_BUILD/'libeval.so',ASSET,'de_dust2',30,backend='optix') as renderer:
        if not resume and not args.pilot:
            ffa_eval(root,'smoke_bc' if short else 'bc100',renderer,bank,net,front,rank,args.smoke)
        key = None
        env = eye = None
        while True:
            if pending:
                tag,complete = pending
                env = eye = key = None
                torch.cuda.empty_cache()
                ffa_eval(root,tag,renderer,bank,net,front,rank,args.smoke)
                benchmark(root,tag,net,front,renderer,rank,args.smoke,complete)
                pending = None
                save(latest)
                dist.barrier()
            current = choose(counts,short)
            if current is None or (args.pilot and step>=args.pilot):
                break
            stage,mode = current
            seen = sum(sum(c.values()) for c in counts)
            easy = stage==0 and seen<5*M
            if (mode,easy)!=key:
                key = mode,easy
                eye = env = None
                n = {'ffa':20,'tdm':4,'round':2}[mode] if not args.smoke else 2
                env = worlds(renderer,bank,mode,n,easy)
                with torch.no_grad():
                    eye = RolloutCamera(env,net,front.vision)
            seed = 1690000+WORLD*step+rank
            start = time.monotonic()
            trace,memory,batch,_ = rollout(env,eye,net,hud,mode,seed,args.smoke)
            batch_stats = torch.stack(((trace[...,12]>0).sum(),trace[...,10].sum(),trace[...,11].sum(),
                                       trace[...,8].sum(),trace[:,0,:,14].sum()))
            dist.all_reduce(batch_stats)
            n,k,d,damage,result = batch_stats.tolist()
            elapsed = time.monotonic()-start
            if n<=0:
                raise RuntimeError('no active decisions')
            scale = .02*min(1.,seen/(2*M))
            style,coverage = adjustment(trace,human,recent,scale,mode)
            rate,metrics = update(ddp,opt,memory,trace,batch,style,mode,seed,rate)
            del trace,memory,batch
            counts[stage][mode] += int(n)
            step += 1
            total = seen+int(n)
            report(root,'rl',stage=stage+1,mode=mode,easy=easy,step=step,counts=counts,seen=total,
                   decisions=int(n),kills=int(k),deaths=int(d),damage=damage,outcome=result,
                   rollout_s=round(elapsed,2),ppo_s=round(time.monotonic()-start-elapsed,2),
                   decisions_s=round(n/(time.monotonic()-start),1),
                   peak_gb=round(torch.cuda.max_memory_allocated()/1e9,2),style=scale,
                   coverage=coverage.item(),**metrics)
            nxt = choose(counts,short)
            boundary = nxt is None or nxt[0]!=stage
            tag = f'smoke_{step}' if short else f'rl_s{stage+1}_{total//M:03d}M'
            if not args.pilot and (boundary or seen//(5*M)!=total//(5*M)):
                pending = tag,boundary
            if boundary or seen//M!=total//M:
                save(root/(tag+'.pt'))
            if short or step==1 or step%5==0 or boundary or seen//M!=total//M:
                save(latest)
                dist.barrier()
    report(root,'rl_done',step=step,counts=counts,short=short)
