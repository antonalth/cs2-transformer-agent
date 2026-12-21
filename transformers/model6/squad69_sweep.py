"""One matched G200 trial per GPU. Only hyperparameters transfer to the full pass."""
import hashlib
import json
import math
import random
import time

import numpy as np
import torch
import torch.distributed as dist

from .executor_data import ASSET, Renderer, write
from .rl_squad67 import report
from .rl_squad67_index import ROOT
from .round_env import load_scenes
from .squad65_hud import TeamHUD
from .squad65_play import play
from .squad69 import Model,LARGE
from .squad69_eval import Camera
from .squad69_long import Supervised
from .squad69_optim import ARMS,Hybrid,recipe,warmup,cooldown
from .squad69_stream import WORLD,SEED,NATIVE,Frozen,Online,schedule,stream
from .team_env import TEAM_BUILD, TeamWorlds


def plans(rows,dev,short):
    rng = random.Random(SEED+1)
    names = sorted({r['map'] for r in rows.values()})
    train = []
    pools = {m:[r for r in rows.values() if r['map']==m] for m in names}
    for pool in pools.values():
        rng.shuffle(pool)
    # Each block draws from several games. Shuffle blocks within each pass over maps.
    for _ in range(1 if short else 8):
        rng.shuffle(names)
        for name in names:
            chosen = [pools[name].pop() for _ in range(1 if short else 4)]
            for row in chosen:
                for clip in rng.sample(row['clips'],1 if short else 4):
                    train.append((name,[(row['sha'],clip)]))
    valid = []
    for row in sorted(dev.values(),key=lambda r:r['map']):
        candidates = [c for c in row['clips'] if c[-1]>=256]
        for clip in rng.sample(candidates,1 if short else 4):
            valid.append((row['map'],[(row['sha'],clip)]))
    if len(names)!=7 or len(dev)!=14 or {r['series'] for r in rows.values()} & {r['series'] for r in dev.values()}:
        raise ValueError('invalid validation split')
    return train,valid


def gather(value):
    out = [None]*WORLD
    dist.all_gather_object(out,value)
    return out


def choose_best(results):
    if {r['arm'] for r in results}!=set(ARMS) or len(results)!=4:
        raise ValueError('incomplete sweep')
    if len({r['starts'] for r in results})!=1 or len({r['plan_hash'] for r in results})!=1:
        raise ValueError('mismatched data or initial worlds')
    good = [r for r in results if math.isfinite(r['score'])]
    if not good:
        raise RuntimeError('no viable trial')
    # Treat a difference below 0.5% in held-out loss as a tie. Use the same DM opponents.
    best = min(r['score'] for r in good)
    tied = [r for r in good if r['score']<=best*1.005]
    return min(tied,key=lambda r:(-r['kd'],-r['damage_min'],r['score'],r['arm']))['arm']


@torch.no_grad()
def evaluate(net,learner,online,dev,valid,front,renderer,folder,short):
    net.eval()
    totals = torch.zeros(7,device='cuda',dtype=torch.float64)
    for (name,_),(demo,bot) in zip(valid,stream(dev,valid,0,0,short,native_offset=22000),strict=True):
        online.switch(name)
        human = online.human(demo)
        native = online.bot(bot)
        _,metric = learner(human,native,1.)
        n = human[1].sum()
        totals += torch.stack((n,metric[1]*n,metric[2],metric[3]*n,metric[4],metric[5]*n,
                               native[1].gt(0).sum()))
        del human,native
    n,h,b,p,sp,raw,bot_n = totals.tolist()
    result = dict(valid=int(n),valid_native=int(bot_n),human=h/n,native=b/len(valid),
                  plan=p/n,spatial=sp/len(valid),unweighted_human=raw/n)
    result['score'] = result['human']+result['native']+result['plan']
    online.close()
    torch.cuda.empty_cache()
    bank = load_scenes()
    hud = TeamHUD('cuda')
    worlds = 2 if short else 12
    env = TeamWorlds(renderer,bank,worlds,dm=True,seats=5,spacing=800,reaction=12,inplace=True)
    eye = Camera(env,net,front.vision)
    trace,start,_,stats = play(env,eye,hud,net,'dm',709010,smoke=short)
    pairs = (trace[:,:,1:,17]==0)&(trace[:,:,1:,12]>0)&(trace[:,:,:-1,12]>0)
    turn = ((trace[...,3:5].diff(dim=2)+180)%360-180).norm(dim=-1)
    seconds = float(trace[...,12].sum())/64
    result.update(kills=stats['kills'],deaths=stats['deaths'],kd=stats['kills']/max(1,stats['deaths']),
                  damage_min=60*float(trace[...,8].sum())/seconds,camera=float(turn[pairs].sum())/seconds,
                  starts=hashlib.sha256(start.cpu().numpy().tobytes()).hexdigest())
    np.savez_compressed(folder/'matches.npz',start=start.cpu().numpy(),trace=trace.cpu().numpy())
    return result


def sweep(args,root,rank,rows,roads,version):
    if args.pilot:
        raise ValueError('use --smoke for the pipeline check')
    short = args.smoke
    arm = tuple(ARMS)[rank]
    cfg = recipe(arm,len(schedule(rows)))
    dev = {r['sha']:r for r in json.loads((ROOT/'index.json').read_text())['items'] if r['split']=='dev'}
    plan,valid = plans(rows,dev,short)
    digest = hashlib.sha256(json.dumps([plan,valid]).encode()).hexdigest()
    folder = root/'sweep'/arm
    folder.mkdir(exist_ok=True,parents=True)
    latest = folder/'latest.pt'
    if (root/'winner.json').exists() or (latest.is_file() and not args.resume):
        raise FileExistsError('completed or existing sweep')
    net = Model(LARGE).cuda()
    learner = Supervised(net)
    opt = Hybrid(net,cfg)
    first = seen = 0
    if latest.exists():
        saved = load(latest)
        if saved['config']!=cfg or saved['index']!=version or saved['plan_hash']!=digest:
            raise ValueError('incompatible sweep')
        first,seen = saved['step'],saved['seen']
        net.load_state_dict(saved['net'])
        opt.load_state_dict(saved['optimizer'])
        del saved
    def save(path,i):
        write(path,dict(net=net.state_dict(),optimizer=opt.state_dict(),arm=LARGE,config=cfg,index=version,
                        plan_hash=digest,step=i,seen=seen,seed=SEED,full=False))
    configs = gather(cfg)
    report(root,'sweep_start',short=short,steps=len(plan),configs=configs,plan_hash=digest,
           labels=sum(g[0][1][-1] for _,g in plan),dev_clips=len(valid),first=first,
           params=sum(p.numel() for p in net.parameters()),planner=sum(p.numel() for p in net.planner.parameters()))
    front = Frozen()
    end = len(plan)
    fork = int(.8*end)
    with Renderer(TEAM_BUILD/'libeval.so',ASSET,'de_dust2',NATIVE*5,backend='optix') as renderer:
        online = Online(front,roads,renderer)
        sums = torch.zeros(8,device='cuda')
        num = 0
        start = time.monotonic()
        try:
            # Logical rank zero on every arm gives all four the identical human and native samples.
            if first<end:
                for i,(human,bot) in enumerate(stream(rows,plan,first,0,short,native_offset=18000),first+1):
                    name,g = plan[i-1]
                    online.switch(name)
                    labels = g[0][1][-1]
                    lr = warmup(cfg['peak'],i/(.1*end)) if i<=fork else cooldown(cfg['peak'],(i-fork)/(end-fork))
                    opt.zero_grad(set_to_none=True)
                    loss,metric = learner(online.human(human),online.bot(bot),1.)
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                    log = short or i in (1,2,fork,end) or i%32==0
                    diag = opt.step(lr,diagnose=log)
                    seen += labels
                    sums += torch.cat((metric,norm.view(1),(norm>1).float().view(1)))
                    num += 1
                    del loss
                    if log:
                        values = (sums/num).tolist()
                        row = dict(arm=arm,lr=lr,wd=cfg['wd']*lr/cfg['peak'],loss=values[0],human=values[1],
                                   native=values[2],plan=values[3],spatial=values[4],norm=values[6],
                                   clipped=values[7],diag=diag)
                        results = gather(row)
                        report(root,'sweep_step',step=i,seen=seen,map=name,seconds=time.monotonic()-start,
                               peak_gb=torch.cuda.max_memory_allocated()/1e9,trials=results)
                        sums.zero_()
                        num = 0
                    if i==fork:
                        save(folder/'stable.pt',i)
                    if i%256==0 or i==end:
                        save(latest,i)
            result = evaluate(net,learner,online,dev,valid,front,renderer,folder,short)
            results = gather(dict(arm=arm,plan_hash=digest,**result))
        finally:
            online.close()
    winner = choose_best(results)
    output = dict(version=version,short=short,winner=winner,config=recipe(winner,cfg['steps']),results=results)
    if rank==0:
        path = root/'winner.json'
        tmp = path.with_suffix('.partial')
        tmp.write_text(json.dumps(output,indent=2,allow_nan=False))
        tmp.replace(path)
    report(root,'sweep_done',**output)
    dist.barrier()
