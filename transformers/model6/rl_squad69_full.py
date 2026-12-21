"""One four-GPU training run for Model 6.9 G, from demonstrations through PPO."""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from .executor_data import ASSET, Renderer, write
from .rl_squad67 import report
from .round_env import load_scenes
from .slow_report import load
from .squad65_hud import TeamHUD
from .squad65_play import play
from .squad69 import Model
from .squad69_eval import Camera
from .squad69_long import Supervised
from .squad69_stream import WORLD,SEED,NATIVE,Frozen,Online,manifest,schedule,stream
from .team_env import TEAM_BUILD, TeamWorlds

STOPS = (1,10,25,50,75,100)
FIELDS = ('loss','human','native','plan','spatial','unweighted_human','grad_norm')


@torch.no_grad()
def benchmark(root,tag,net,front,renderer,rank,smoke=False,complete=True):
    """Fixed starts across stages, one independent seed block per GPU."""
    net.eval()
    n = 2 if smoke else 6
    folder = root/'matches'
    folder.mkdir(exist_ok=True)
    bank = load_scenes()
    hud = TeamHUD('cuda')
    dm = TeamWorlds(renderer,bank,n,dm=True,seats=5,spacing=800,reaction=12,inplace=True)
    rd = TeamWorlds(renderer,bank,n,dm=False,seats=5,inplace=True)
    eye = Camera(dm,net,front.vision)
    cases = [('dm',0),('late',1),('full',2)] if complete else [('dm',0)]
    for kind,k,mode in [(kind,k,'normal') for kind,k in cases]+(
            [('dm',0,'no_plan'),('full',2,'no_plan')] if complete else []):
        net.mode = mode
        label = tag if mode=='normal' else tag+'_no_plan'
        env = dm if k==0 else rd
        seed = 696000+10*rank+k
        trace,start,_,stats = play(env,eye,hud,net,kind,seed,smoke=smoke)
        initial = folder/f'start_{kind}_{rank}.npy'
        if initial.exists():
            np.testing.assert_array_equal(np.load(initial),start.cpu().numpy())
        else:
            np.save(initial,start.cpu().numpy())
        np.savez_compressed(folder/f'{label}_{kind}_{rank}.npz',trace=trace.cpu().numpy(),
                            start=start.cpu().numpy(),info=json.dumps(stats))
        live = trace[...,12]>0
        ok = live[:,:,1:] & live[:,:,:-1] & (trace[:,:,1:,17]==0)
        turn = ((trace[...,3:5].diff(dim=2)+180)%360-180).norm(dim=-1)
        contact = ok & trace[:,:,:-1,7].gt(0)
        wins = (trace[...,10].sum((1,2))>trace[...,11].sum((1,2)) if kind=='dm'
                else trace[:,0,:,14].sum(-1)>0)
        stats = torch.stack((trace[...,10].sum(),trace[...,11].sum(),trace[...,8].sum(),
                             trace[...,12].sum()/64,wins.sum(),
                             turn[ok].sum(),ok.sum(),turn[contact].sum(),contact.sum(),
                             ((turn>20)&ok).sum(),(trace[:,0,:,15].sum(-1)==4).logical_and(
                                 trace[:,0,:,14].sum(-1)>0).sum()))
        dist.all_reduce(stats)
        kills,deaths,damage,sec,wins,angle,pairs,vis,num,snaps,clock = stats.tolist()
        report(root,'benchmark',tag=label,mode=kind,worlds=n*WORLD,kills=int(kills),deaths=int(deaths),
               kd=kills/max(deaths,1),wins=int(wins),clock_wins=int(clock),damage_min=60*damage/max(sec,1),
               camera=16*angle/max(pairs,1),visible_turn=16*vis/max(num,1),snaps_min=960*snaps/max(pairs,1))
    net.mode = 'normal'
    net.train()


def train(args,root,rank,rows,roads,version):
    net = Model('G').cuda()
    plan = schedule(rows,args.smoke)
    if args.pilot:
        plan = plan[:args.pilot]
    total = sum(c[-1] for _,g in plan for _,c in g)
    opt = torch.optim.AdamW([dict(params=[p for p in net.parameters() if (p.ndim>1)==matrix],
                                  weight_decay=.05 if matrix else 0.) for matrix in (True,False)],
                            lr=.0003,betas=(.9,.95),fused=True)
    first,seen = 0,0
    stops = [100] if args.smoke or args.pilot else list(STOPS)
    latest = root/'bc_latest.pt'
    if (root/'bc_complete.pt').exists():
        raise FileExistsError('completed BC run')
    if latest.exists():
        if not args.resume:
            raise FileExistsError('choose a new run name')
        saved = load(latest)
        if saved['index']!=version or saved['total']!=total or saved['seed']!=SEED:
            raise ValueError('incompatible training schedule')
        first,seen,stops = saved['step'],saved['seen'],saved['remaining']
        if seen!=sum(c[-1] for _,g in plan[:first] for _,c in g):
            raise ValueError('resume coverage error')
        net.load_state_dict(saved['net'])
        opt.load_state_dict(saved['optimizer'])
        del saved
    ddp = DDP(Supervised(net),device_ids=[rank],gradient_as_bucket_view=True)
    def save(path,step):
        if rank==0:
            write(path,dict(net=net.state_dict(),optimizer=opt.state_dict(),step=step,arm='G',seed=SEED,
                            index=version,seen=seen,total=total,remaining=stops,
                            full=not (args.smoke or args.pilot)))
    report(root,'bc_start',smoke=args.smoke,first=first,steps=len(plan),seen=seen,total=total,
           maps=len(roads),demos=len(rows),index=version,params=sum(p.numel() for p in net.parameters()))
    front = Frozen()
    with Renderer(TEAM_BUILD/'libeval.so',ASSET,'de_dust2',NATIVE*5,backend='optix') as renderer:
        online = Online(front,roads,renderer)
        def evaluate(step):
            if stops and seen*100>=stops[0]*total:
                tag = f'bc{stops[0]:03d}'
                save(root/(tag+'.pt'),step)
                online.close()
                torch.cuda.empty_cache()
                benchmark(root,tag,net,front,renderer,rank,args.smoke or bool(args.pilot))
                stops.pop(0)
                save(latest,step)
                dist.barrier()
        if first:
            evaluate(first)
        start = time.monotonic()
        old = seen
        totals = torch.zeros(len(FIELDS),device='cuda')
        count = 0
        try:
            for i,(human,bot) in enumerate(stream(rows,plan,first,rank,args.smoke),first+1):
                name,group = plan[i-1]
                n = group[rank][1][-1] if rank<len(group) else 0
                global_count = sum(c[-1] for _,c in group)
                online.switch(name)
                batch = online.human(human)
                native = online.bot(bot)
                lr = .0003*min(1.,(seen+global_count)/(.02*total),.1+.9*(total-seen)/(.10*total))
                for g in opt.param_groups:
                    g['lr'] = lr
                opt.zero_grad(set_to_none=True)
                loss,metric = ddp(batch,native,WORLD*n/global_count)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                seen += global_count
                totals += torch.cat((metric,norm.view(1)))
                count += 1
                del batch,native,loss
                due = bool(stops and seen*100>=stops[0]*total)
                if i<=4 or i%25==0 or args.smoke or due:
                    dist.all_reduce(totals)
                    values = (totals/(WORLD*count)).tolist()
                    elapsed = time.monotonic()-start
                    report(root,'train',step=i,seen=seen,percent=100*seen/total,lr=lr,map=name,
                           decisions_s=round((seen-old)/elapsed),peak_gb=round(torch.cuda.max_memory_allocated()/1e9,2),
                           **dict(zip(FIELDS,values)))
                    totals.zero_()
                    count = 0
                if i%100==0 or i==1 or due:
                    save(latest,i)
                if due:
                    evaluate(i)
                    start,old = time.monotonic(),seen
        finally:
            online.close()
    if seen!=total or stops:
        raise RuntimeError('missing labels or evaluations')
    save(root/'bc_complete.pt',len(plan))
    dist.barrier()
    report(root,'bc_done',seen=seen,total=total)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('bc','rl','profile','scale','sweep'))
    parser.add_argument('name')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--pilot',type=int,default=0,help='limit BC to this many batches for throughput checks')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--large',action='store_true',help='G200 with setup2 hybrid optimization')
    args = parser.parse_args()
    if not args.name.isidentifier() or args.pilot<0 or (args.smoke and args.pilot):
        parser.error('simple run name required')
    root = Path('/out/squad69')/args.name
    root.mkdir(exist_ok=True,parents=True)
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    torch.manual_seed(SEED)
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank),timeout=timedelta(minutes=20))
    try:
        if dist.get_world_size()!=WORLD:
            raise RuntimeError('four GPUs required')
        with torch.cuda.stream(torch.cuda.Stream()):
            rows,roads,version = manifest()
            if args.stage=='scale':
                from .squad69_profile import scale_test
                scale_test(root,rank)
            elif args.stage=='profile':
                from .squad69_profile import run
                run(root,rank,rows,roads)
            elif args.stage=='sweep':
                from .squad69_sweep import sweep
                sweep(args,root,rank,rows,roads,version)
            elif args.stage=='bc' and args.large:
                from .squad69_fit import fit
                fit(args,root,rank,rows,roads,version,benchmark)
            elif args.stage=='bc':
                train(args,root,rank,rows,roads,version)
            else:
                from .squad69_ppo import train_rl
                train_rl(args,root,rank,rows,version,benchmark)
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    main()
