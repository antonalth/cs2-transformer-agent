"""One independent arm per GPU. Identical schedules, no gradient communication."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import time

import torch

from .executor_data import ASSET, Renderer, write
from .slow_report import load
from .squad7 import Model7, ARMS
from .squad69 import Model, LARGE, spatial_loss
from .squad69_long import Supervised, visual, imitation
from .squad69_optim import warmup,cooldown
from .squad69_stream import Frozen,NATIVE,Online,manifest,schedule,stream
from .team_env import TEAM_BUILD

SEED = 7073
# Additional matched training runs remove one component from B at a time.
CONTROLS = ('G','B_static','B_one','B_noprev')
LITE = ('A_lite','B_lite','A_sim','B_sim')
STATIC_SIM = ('B_static_sim','A_static_sim','B_goal_sim','B_limit_sim')


def build(name,weights):
    torch.manual_seed(SEED)
    if name in ('G','base'):
        net = Model(LARGE)
        net.load_state_dict(weights,strict=True)
    else:
        net = Model7(name[0],weights)
        if name=='B_static' or name in STATIC_SIM:
            net.static_executor(guided=name in ('B_goal_sim','B_limit_sim'),
                                limited=name=='B_limit_sim')
        elif name=='B_one':
            net.slots = 1
        elif name=='B_noprev':
            net.mode = 'no_prev'
        elif name in LITE:
            net.simplify()
    return net


def batches(rows,start,steps):
    # Draw without replacement from the untouched suffix of the G200 schedule.
    # Preserve some file locality to avoid expanding the same demos on every step.
    groups = {}
    for name,group in schedule(rows)[start:]:
        if name=='de_dust2':
            for sha,c in group:
                groups.setdefault(sha,[]).append((sha,c))
    rng = random.Random(SEED)
    blocks = []
    for group in groups.values():
        rng.shuffle(group)
        blocks.extend(group[i:i+12] for i in range(0,len(group),12))
    rng.shuffle(blocks)
    plan = [('de_dust2',[pair]) for block in blocks for pair in block]
    if len(plan)<steps:
        raise ValueError(f'only {len(plan)} fresh Dust II clips')
    return plan[:steps]


def optimizer(net):
    # Lower peak for transferred weights. One shared WSD multiplier.
    groups = {}
    for key,p in net.named_parameters():
        peak = .0005 if key.startswith('v7.') else .000012 if key.startswith(
            ('planner.','image.','read.','trunk.')) else .00004
        decay = .05 if p.ndim>1 else 0.
        groups.setdefault((peak,decay),[]).append(p)
    return torch.optim.AdamW([dict(params=g,peak=lr,lr=lr,weight_decay=decay)
                              for (lr,decay),g in groups.items()],betas=(.9,.95),fused=True)


def loss7(net,human,bot,native_pose=None):
    def forward(data,action,valid,continuous):
        f,grid = visual(net,data,features_only=True)
        live,fresh = data[-2:]
        # Drop a complete run of three refreshes occasionally. Preserve the
        # first plan, never make a decision using a plan issued in the future.
        n = live.size(-1)//8
        j = torch.arange(n,device=f.device)
        skip = (j%4!=0) & (torch.rand((n+3)//4,device=f.device)[j//4]<.16)
        p,v,z,c = net.sequence(f[None],live[None],fresh[None],action[None],valid[None],
                               skip=skip,continuous=continuous)
        return p[0],z,c,grid
    data,valid,a,pose = human
    p,z,ctx,_ = forward(data,a,valid,True)
    bc,_ = imitation(p,a,valid[...,None].expand_as(a[...,0]))
    short,region = net.losses(z,ctx,pose[None])
    data,ticks,a,labels = bot
    p,native_states,native_ctx,grid = forward(data,a,ticks>0,False)
    native,_ = imitation(p,a,torch.arange(4,device=p.device)<ticks[...,None])
    spatial = spatial_loss(net.image,grid,labels.flatten(0,1))
    loss = bc+native+.5*spatial+.35*short+.05*region
    extra = region
    if native_pose is not None:
        # The 64-frame clip ends at a hard label boundary. The actor never sees poses.
        padded = torch.nn.functional.pad(native_pose,(0,0,0,36))
        extra,_ = net.losses(native_states,native_ctx,padded[None],fresh=data[-1][None])
        loss = loss+.35*extra
    return loss,torch.stack((loss,bc,native,short,spatial,extra)).detach()


def log(folder,kind,**values):
    msg = json.dumps(dict(event=kind,time=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                          arm=folder.name,**values),allow_nan=False)
    print(msg,flush=True)
    with (folder/'events.jsonl').open('a') as f:
        print(msg,file=f)


def train(root,name,args):
    folder = root/name
    folder.mkdir(exist_ok=True)
    rows,roads,version = manifest()
    ck = load(root/'resume.pt')
    if ck['index']!=version or ck['arm']!=LARGE:
        raise ValueError('incompatible base')
    plan = batches(rows,ck['step'],args.steps)
    digest = hashlib.sha256(json.dumps(plan).encode()).hexdigest()
    net = build(name,ck['net']).cuda().train()
    if args.stereo:
        net.enable_stereo()
    opt = optimizer(net)
    old = Supervised(net) if name=='G' else None
    latest = folder/'latest.pt'
    i = seen = 0
    cfg = dict(base=ck['step'],digest=digest,seed=SEED,steps=args.steps,name=name)
    if args.stereo:
        from .sound_cues import profile
        cfg['stereo'] = True
        cfg.update(profile())
    del ck
    if latest.exists():
        saved = load(latest)
        if saved['config']!=cfg:
            raise ValueError('resume configuration differs')
        net.load_state_dict(saved['net'])
        opt.load_state_dict(saved['optimizer'])
        i,seen = saved['step'],saved['seen']
        del saved
    log(folder,'start',cursor=i,params=sum(p.numel() for p in net.parameters()),**cfg)
    if i>=args.until:
        return
    front = Frozen()
    first,initial = i,seen
    with Renderer(TEAM_BUILD/'libeval.so',ASSET,'de_dust2',NATIVE*5,backend='optix') as renderer:
        on = Online(front,roads,renderer)
        on.switch('de_dust2')
        start = time.monotonic()
        count = 0
        total = torch.zeros(7,device='cuda')
        try:
            # rank zero by design: every worker gets the identical human and native stream.
            it = stream(rows,plan[:args.until],first,0,False,native_offset=17000,stereo=args.stereo)
            for i,(h,b) in enumerate(it,first+1):
                torch.cuda.manual_seed(SEED+i)
                human,native = on.human(h),on.bot(b)
                progress = i/args.steps
                mult = warmup(1.,i/min(100,.05*args.steps))*cooldown(1.,(progress-.8)/.2)
                for g in opt.param_groups:
                    g['lr'] = g['peak']*mult
                opt.zero_grad(set_to_none=True)
                if old is not None:
                    loss,stats = old(human,native,1.)
                else:
                    poses = None
                    if name.endswith('_sim'):
                        poses = on.native.select(on.native.scan()).transpose(0,1).contiguous()
                    loss,stats = loss7(net,human,native,poses)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                seen += plan[i-1][1][0][1][-1]
                total += torch.cat((stats,norm.view(1)))
                count += 1
                del loss,human,native
                if i<=first+3 or i%25==0 or i==args.until:
                    scores = (total/count).tolist()
                    elapsed = time.monotonic()-start
                    log(folder,'train',step=i,seen=seen,scale=mult,seconds=elapsed,
                        human_per_s=round((seen-initial)/elapsed),step_s=elapsed/(i-first),
                        loss=scores[0],human=scores[1],native=scores[2],plan=scores[3],
                        spatial=scores[4],region=scores[5] if name in ('C','D') else None,
                        native_plan=scores[5] if name.endswith('_sim') else None,
                        grad_norm=scores[6],peak_gb=torch.cuda.max_memory_allocated()/1e9)
                    total.zero_()
                    count = 0
                if i%256==0 or i in (50,100) or i==args.until:
                    state = dict(net=net.state_dict(),config=cfg,step=i,seen=seen)
                    if i==args.until:
                        write(folder/f'step{i}.pt',state)
                    write(latest,dict(state,optimizer=opt.state_dict()))
        finally:
            on.close()
    if i!=args.until:
        raise RuntimeError('incomplete training')
    log(folder,'complete',step=i,seen=seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['train','eval','report','empty'])
    parser.add_argument('name')
    parser.add_argument('--steps',type=int,default=4096)
    parser.add_argument('--until',type=int,required=True)
    parser.add_argument('--arms',nargs='+',default=list(ARMS))
    parser.add_argument('--suite',default='initial')
    parser.add_argument('--blocks',nargs='+',type=int,default=[0])
    parser.add_argument('--stereo',action='store_true',help='Opt in to the local 24 kHz team mixer')
    args = parser.parse_args()
    if not args.name.isidentifier() or not 1<=args.until<=args.steps:
        parser.error('invalid run or step range')
    if args.stereo and (args.stage not in ('train','eval') or
                        (args.stage=='train' and 'G' in args.arms)):
        parser.error('stereo is available for Model 7 training and evaluation')
    root = Path('/out/squad7')/args.name
    if args.stage=='report':
        if args.suite in ('empty','empty_lite','empty_static','empty_check'):
            if args.suite=='empty_lite':
                args.suite = 'lite'
            from .squad7_empty import report
        elif args.suite in ('feedback','feedback_ticks'):
            from .squad7_diagnostics import report
        elif args.suite=='routes':
            from .squad7_routes import report
        else:
            from .squad7_report import report
        report(root,args)
        return
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.stage=='train':
            if len(args.arms)!=4 or len(set(args.arms))!=4 or not set(args.arms)<=set(ARMS+CONTROLS+LITE+STATIC_SIM):
                parser.error('select four distinct arms')
            train(root,args.arms[rank],args)
        elif args.stage=='empty':
            from .squad7_empty import run
            run(root,rank,args)
        else:
            from .squad7_eval import evaluate
            evaluate(root,rank,args)


if __name__=='__main__':
    main()
