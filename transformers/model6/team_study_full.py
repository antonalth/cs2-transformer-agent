"""Online, resumable, synchronized seven-map training of the selected policy."""
from datetime import timedelta
import hashlib
import json
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.checkpoint import checkpoint

from . import quick_team as qt
from . import squad69_stream as feed
from .squad66 import boundaries
from .squad69_long import visual,imitation
from .squad69_optim import Hybrid,recipe,warmup,cooldown
from .squad7 import select_plan
from .team_study import ROOT
from .team_study_net import build,Study


def recompute(fn,*x):
    if torch.is_grad_enabled():
        # Pinned save_on_cpu reloads tensors in contiguous order. In particular
        # a transposed stereo grid otherwise switches Linear's backward graph
        # between the original forward and the checkpoint replay.
        return checkpoint(fn,*(t.contiguous() for t in x),use_reentrant=False,preserve_rng_state=False)
    return fn(*x)


def sensory(net,data,tile=256,*,with_ally=False,critic=None):
    """Keep 60 seconds of team context. Recompute just the short per-player window."""
    rgb,patches,motion,cut,idx,pcm,live,fresh = data
    valid = ~cut
    if idx is None:
        idx = torch.arange(len(rgb),device=rgb.device)
    local = qt.flow(rgb,cut)
    tail = pcm.roll(1,0)[:,:,-100:].masked_fill(cut[:,None,None],0.)
    audio = torch.cat((tail,pcm),-1)
    chunks = [slice(i,i+tile) for i in range(0,len(rgb),tile)]
    pieces = [recompute(net.encode,rgb[c],patches[c],motion[c],local[c],audio[c]) for c in chunks]
    x = torch.cat([part[0] for part in pieces])
    # Run temporal attention in chronological slices with exactly two 15-frame
    # prefixes. Preserve the true life boundaries inside each slice.
    def local_trunk(a,b):
        return net.trunk(a[None],b[None],torch.ones_like(b[None]))[0].flatten(1)
    contexts = []
    for i in range(0,len(rgb),96):
        first = max(i-30,0)
        h = recompute(local_trunk,x[first:i+96],cut[first:i+96])
        contexts.append(h[i-first:])
    h = torch.cat(contexts)
    packed = h.new_zeros(live.numel(),h.size(1)).index_copy(0,idx,h).view(1,5,live.size(1),-1)
    life = boundaries(live[None],fresh[None])
    reset = F.pad(life[:,:,:-7],(7,0),value=True).unflatten(2,(-1,8)).any(-1)
    plans = net.plans(packed[:,:,::8],live[None,:,::8],reset)
    z,_ = select_plan(plans,life,mode='hold' if 'hold' in net.opts else 'normal')
    intent = z.flatten(0,2)[idx]
    outputs = [recompute(net.act,h[c],intent[c],v,d,a,valid[c]) for c,(_,v,d,a) in zip(chunks,pieces)]
    u = torch.cat(outputs)
    p = u.new_zeros(live.numel(),4,15).index_copy(0,idx,u).view(5,live.size(1),4,15)
    if critic is not None:
        value = critic(torch.cat((net.state(h),intent),-1)).float()
        values = value.new_zeros(live.numel(),2).index_copy(0,idx,value)
        return p,values.view(*live.shape,2)
    grid = torch.cat([part[3] for part in pieces])
    if with_ally:
        grid = torch.cat((grid,torch.cat([net.ally(part[1]).float() for part in pieces])),-1)
    return p,plans,grid


def predict(net,data):
    if isinstance(net,Study):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return sensory(net,data)
    f,grid = visual(net,data,features_only=True)
    live,fresh = data[-2:]
    p,_,plans,_ = net.sequence(f[None],live[None],fresh[None],None,None)
    return p[0],plans,grid


class Objective(torch.nn.Module):
    def __init__(self,net):
        super().__init__()
        self.net = net

    def forward(self,human,native,bot_pose,scale):
        inputs,valid,action,pose = human
        p,z,_ = predict(self.net,inputs)
        h,_ = imitation(p.float(),action,valid[...,None].expand_as(action[...,0]))
        hp = self.net.losses(z.float(),None,pose[None])[0]
        inputs,ticks,action,truth = native
        p,z,grid = predict(self.net,inputs)
        b,_ = imitation(p.float(),action,torch.arange(4,device=p.device)<ticks[...,None])
        bp = self.net.losses(z.float(),None,F.pad(bot_pose,(0,0,0,36))[None],fresh=inputs[-1][None])[0]
        spatial = qt.spatial_loss(self.net.image,grid.float(),truth.flatten(0,1))
        loss = scale*(h+.35*hp)+b+.35*bp+.5*spatial
        return loss,torch.stack([loss,h*scale,b,hp*scale,bp,spatial]).detach()


def train_full(rank,args):
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank),timeout=timedelta(minutes=15))
    try:
        assert dist.get_world_size()==4 and len(args.arms)==1
        run(rank,args)
    finally:
        dist.destroy_process_group()


def run(rank,args):
    tag = args.arms[0]
    folder = ROOT/args.name/tag
    folder.mkdir(exist_ok=True,parents=True)
    rows,roads,version = feed.manifest()
    plan = feed.schedule(rows)
    total = sum(clip[-1] for _,g in plan for _,clip in g)
    optcfg = recipe('C',len(plan))
    # A pilot can exercise max length and all seven assets without changing the
    # production schedule, or its optimizer hyperparameters.
    pilot = args.name.startswith('verify')
    if pilot:
        plan = feed.schedule(rows,True)
    cfg = dict(tag=tag,seed=args.seed,index=version,optimizer=optcfg,total=total,smoke=pilot,
               schedule=hashlib.sha256(json.dumps(plan).encode()).hexdigest(),
               maps=sorted(roads),steps=len(plan),native_offset=31000,stereo='steam-balanced')
    final = min(args.until or len(plan),len(plan))
    net = build(tag,args.seed).cuda().train()
    labels = None
    if args.pro:
        from .pro_supervision import ProObjective,attach,Labels,RECIPE
        labels = Labels(audit=pilot)
        attach(net)
        cfg['supervision'] = RECIPE
        cfg['native_offset'] = 55000
        cfg['metrics'] = ['loss','human_action','human_plan','human_enemy','human_friend',
                          'sim_enemy','sim_friend','grad_norm']
    opt = Hybrid(net,optcfg,legacy=not args.pro)
    latest = folder/'latest.pt'
    i = first = seen = 0
    if args.resume:
        state = torch.load(latest,map_location='cpu',weights_only=True,mmap=True)
        if cfg!=state['config']:
            raise ValueError('schedule changed since previous save')
        first,seen = state['step'],state['seen']
        if seen!=sum(c[-1] for _,g in plan[:first] for _,c in g):
            raise ValueError('wrong label cursor')
        net.load_state_dict(state['net'])
        opt.load_state_dict(state['optimizer'])
        torch.cuda.set_rng_state(state['random'][rank])
        del state
    elif latest.exists():
        raise FileExistsError(latest)
    if first>=final:
        return
    ddp = DDP(ProObjective(net) if args.pro else Objective(net),device_ids=[rank],gradient_as_bucket_view=True,find_unused_parameters=True,
              broadcast_buffers=False)
    def log(kind,**values):
        if not rank:
            qt.log(folder,kind,timestamp=time.time(),**values)
    def save(step,snapshot):
        rng = [None]*4
        dist.all_gather_object(rng,torch.cuda.get_rng_state())
        if not rank:
            model = dict(config=cfg,step=step,seen=seen,net=net.state_dict())
            qt.store(latest,dict(model,optimizer=opt.state_dict(),random=rng))
            if snapshot:
                if args.pro:
                    model['net'] = {k:v for k,v in model['net'].items() if not k.startswith('ally.')}
                qt.store(folder/f'step{step}.pt',model)
            log('save',step=step,seen=seen,snapshot=snapshot)
        dist.barrier()
    log('full_start',config=cfg,first=first,demos=len(rows),params=sum(p.numel() for p in net.parameters()))
    front = feed.Frozen()
    sums = torch.zeros(8 if args.pro else 7,device='cuda')
    coverage = torch.zeros(6,device='cuda',dtype=torch.long)
    start = time.monotonic()
    initial = seen
    n = 0
    with feed.Renderer(labels.team if labels else feed.TEAM_BUILD/'libeval.so',feed.ASSET,'de_dust2',feed.NATIVE*5,backend='optix') as r:
        on = feed.Online(front,roads,r,labels=labels)
        try:
            stream = feed.stream(rows,plan[:final],first,rank,pilot,native_offset=cfg['native_offset'],stereo=True,vision_only=args.pro)
            for i,(h,b) in enumerate(stream,first+1):
                name,g = plan[i-1]
                weight = g[rank][1][-1] if rank<len(g) else 0
                count = sum(c[-1] for _,c in g)
                on.switch(name)
                human = on.human(h)
                if args.pro:
                    native = labels.images(on,b)
                    pose = None
                    for j,truth in enumerate((human[-1],native[-1])):
                        if j==0 and not weight:
                            continue
                        vis = truth[...,2]>0
                        foe = truth[...,3]>0
                        coverage[j*3] += len(vis)
                        coverage[j*3+1] += foe.any(-1).sum()
                        coverage[j*3+2] += (vis&~foe).any(-1).sum()
                else:
                    native = on.bot(b)
                    pose = on.native.select(on.native.scan()).transpose(0,1).contiguous()
                opt.zero_grad(set_to_none=True)
                loss,metric = ddp(human,native,pose,4*weight/count)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                progress = i/optcfg['steps']
                lr = warmup(optcfg['peak'],progress/.02)*cooldown(1.,(progress-.8)/.2)
                diagnose = args.pro and (i==first+1 or i%500==0)
                changes = opt.step(lr,diagnose=diagnose)
                if diagnose:
                    log('updates',step=i,components=changes)
                seen += count
                n += 1
                sums += torch.cat([metric,norm.view(1)])
                del loss,metric,human,native,pose
                end = i==final
                if i<=first+3 or pilot or end or i%20==0:
                    dist.all_reduce(sums)
                    vals = (sums/(n*4)).tolist()
                    elapsed = time.monotonic()-start
                    if args.pro:
                        dist.all_reduce(coverage)
                        stats = coverage.tolist()
                        coverage.zero_()
                        log('visible',step=i,human=stats[:3],sim=stats[3:])
                        if not stats[4] or not stats[5]:
                            raise RuntimeError('missing native enemy or ally labels')
                    log('full_fit',step=i,seen=seen,percent=100*seen/total,ms=round(elapsed*1000/(i-first),1),
                        human_per_s=round((seen-initial)/elapsed),map=name,lr=lr,losses=vals,
                        gb=torch.cuda.max_memory_allocated()/1e9)
                    n = 0
                    sums.zero_()
                    if args.deadline:
                        stop = torch.tensor([int(time.time()>=args.deadline)],device='cuda')
                        dist.all_reduce(stop,op=dist.ReduceOp.MAX)
                        end |= bool(stop.item())
                if end or i%250==0 or i in (1,20,100) or pilot and i==first+1:
                    save(i,end or i%2000==0 or i in (100,500,1000))
                if end:
                    break
        finally:
            on.close()
    if not pilot and i==len(plan):
        assert seen==total
    log('full_stop',step=i,seen=seen,completed=i==len(plan),pilot=pilot)
