"""Distributed pretraining on all labels with independent setup2 cooldowns."""
import copy
import json
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from .executor_data import ASSET, Renderer, write
from .rl_squad67 import report
from .slow_report import load
from .squad69 import Model,LARGE
from .squad69_long import Supervised
from .squad69_optim import Hybrid,recipe,warmup,cooldown
from .squad69_stream import WORLD,SEED,NATIVE,Frozen,Online,schedule,stream
from .team_env import TEAM_BUILD


def selection(root,steps,version,short):
    path = root/'winner.json'
    if short and not path.exists():
        return recipe('D',steps)
    data = json.loads(path.read_text())
    cfg = recipe(data['winner'],steps)
    if data['version']!=version or data['config']!=cfg or (data['short'] and not short):
        raise ValueError('incompatible sweep')
    return cfg


def fit(args,root,rank,rows,roads,version,benchmark):
    short = args.smoke or bool(args.pilot)
    plan = schedule(rows)
    cfg = selection(root,len(plan),version,short)
    if args.smoke:
        plan = schedule(rows,True)
    if args.pilot:
        plan = plan[:args.pilot]
    total = sum(c[-1] for _,g in plan for _,c in g)
    latest = root/'bc_latest.pt'
    if (root/'bc_complete.pt').exists() or (latest.exists() and not args.resume):
        raise FileExistsError(root)
    def create(saved=None):
        net = Model(LARGE).cuda()
        opt = Hybrid(net,cfg)
        if saved is not None:
            net.load_state_dict(saved['net'])
            opt.load_state_dict(saved['optimizer'])
        runner = DDP(Supervised(net),device_ids=[rank],gradient_as_bucket_view=True)
        return net,opt,runner

    stops = [100] if short else [1,10,25,50,75,100]
    first = seen = 0
    branch = None
    if latest.exists():
        state = load(latest)
        if (state['index']!=version or state['seed']!=SEED or state['total']!=total or
                state['config']!=cfg or state['full']!= (not short)):
            raise ValueError('wrong resume data')
        first,seen,stops = state['step'],state['seen'],state['remaining']
        if seen!=sum(c[-1] for _,g in plan[:first] for _,c in g):
            raise ValueError('incorrect cursor')
        main = create(state)
        if state['branch']:
            branch = create(state['branch'])
        del state
    else:
        main = create()

    def pack(model):
        return dict(net=model[0].state_dict(),optimizer=model[1].state_dict())

    def save(path,step,selected=False):
        if rank==0:
            current = branch if selected and branch else main
            state = pack(current)
            state.update(step=step,arm=LARGE,config=cfg,index=version,seed=SEED,seen=seen,total=total,
                         remaining=stops,full=not short,branch=pack(branch) if branch and not selected else None)
            write(path,state)

    def update(model,batch,lr,diagnose):
        net,opt,runner = model
        opt.zero_grad(set_to_none=True)
        loss,stats = runner(*batch)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        diag = opt.step(lr,diagnose=diagnose)
        return torch.cat((stats,norm.reshape(1),(norm>1).float().reshape(1))),diag

    report(root,'bc_start',arm=LARGE,config=cfg,short=short,first=first,steps=len(plan),seen=seen,total=total,
           maps=len(roads),demos=len(rows),index=version,params=sum(p.numel() for p in main[0].parameters()),
           planner=sum(p.numel() for p in main[0].planner.parameters()))
    front = Frozen()
    with Renderer(TEAM_BUILD/'libeval.so',ASSET,'de_dust2',NATIVE*5,backend='optix') as renderer:
        online = Online(front,roads,renderer)
        def evaluate(i):
            nonlocal branch
            label = f'bc{stops[0]:03d}'
            online.close()
            torch.cuda.empty_cache()
            if branch:
                if rank==0:
                    write(root/(label+'_stable.pt'),dict(net=main[0].state_dict(),arm=LARGE,step=i,config=cfg))
            save(root/(label+'.pt'),i,True)
            benchmark(root,label,(branch or main)[0],front,renderer,rank,short)
            last = stops.pop(0)
            if last==100:
                if seen!=total or stops or not branch:
                    raise RuntimeError('missing final cooldown')
                save(root/'bc_complete.pt',i,True)
            branch = None
            if last!=100:
                save(latest,i)
            dist.barrier()
            torch.cuda.empty_cache()

        if stops and seen*100>=stops[0]*total:
            evaluate(first)
        start = time.monotonic()
        old = seen
        sums = torch.zeros(8,device='cuda')
        count = 0
        try:
            for i,(human,bot) in enumerate(stream(rows,plan,first,rank,args.smoke),first+1):
                name,group = plan[i-1]
                n = group[rank][1][-1] if rank<len(group) else 0
                labels = sum(c[-1] for _,c in group)
                next_seen = seen+labels
                end = total*stops[0]/100
                if stops[0]>1 and branch is None and next_seen>.8*end:
                    # Make an independent optimizer including moments. Never alias stable tensors.
                    main[1].zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    branch = create(copy.deepcopy(pack(main)))
                    report(root,'fork',step=i-1,seen=seen,end_percent=stops[0])
                online.switch(name)
                batch = online.human(human),online.bot(bot),WORLD*n/labels
                lr = warmup(cfg['peak'],next_seen/((.1 if short else .02)*total))
                due = next_seen>=end
                log = i<=4 or i%25==0 or short or due
                stats,diag = update(main,batch,lr,log and rank==0)
                decayed = None
                if branch:
                    branch_lr = cooldown(cfg['peak'],(next_seen-.8*end)/(.2*end))
                    decayed,_ = update(branch,batch,branch_lr,False)
                del batch
                seen = next_seen
                sums += stats
                count += 1
                if log:
                    dist.all_reduce(sums)
                    if decayed is not None:
                        dist.all_reduce(decayed)
                    metrics = dict(zip(('loss','human','native','plan','spatial','unweighted_human',
                                        'grad_norm','clipped'),(sums/(WORLD*count)).tolist()))
                    report(root,'train',step=i,seen=seen,percent=100*seen/total,lr=lr,map=name,
                           wd=cfg['wd']*lr/cfg['peak'],cooled_lr=branch_lr if branch else None,
                           cooled_loss=decayed[0].item()/WORLD if branch else None,diag=diag,
                           decisions_s=round((seen-old)/(time.monotonic()-start)),
                           peak_gb=round(torch.cuda.max_memory_allocated()/1e9,2),**metrics)
                    sums.zero_()
                    count = 0
                if i%400==0 or i==1 or due:
                    save(latest,i)
                if due:
                    evaluate(i)
                    start,old = time.monotonic(),seen
        finally:
            online.close()
    if seen!=total or stops:
        raise RuntimeError('unfinished supervised schedule')
    report(root,'bc_done',seen=seen,total=total)
