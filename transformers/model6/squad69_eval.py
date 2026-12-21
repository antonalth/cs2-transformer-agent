"""Visual interventions and matched, policy-controlled team matches for 6.9."""
from types import SimpleNamespace
import json

import numpy as np
import torch

from .fast import capture
from .motion import Motion
from .rl_squad69_data import VISION,ASSET,Renderer,encoder,TeamHUD,TeamWorlds,TEAM_BUILD,load_scenes
from .slow_report import load
from .squad65_play import play
from .squad69 import Model

STARTS = (681200,681300)


class Camera:
    """The live path has only RGB and per-seat life resets."""
    def __init__(self,env,net,vision):
        self.rgb = env.rgb
        self.net,self.vision = net,vision
        self.reset = torch.ones(env.n,device='cuda',dtype=torch.bool)
        self.confidence = torch.zeros(env.n,device='cuda')
        self.cfg = SimpleNamespace(steering=dict(smooth=0.,gentle=0.,damping=0.),
                                   sigma=0.,temp=.7,threshold=0.)
        self.motion = Motion('cuda',env.n,grid=True)
        self.cache = net.trunk.new_cache(env.n,torch.bfloat16)
        for _ in range(3):
            self.step()
        self.graph = capture(self.step)

    def begin(self):
        self.reset.fill_(True)
        for entry in self.cache:
            entry.zero_()

    def step(self):
        flow = self.motion.live(self.rgb,self.reset)
        p = self.vision(self.rgb).bfloat16()
        x,_ = self.net.features(self.rgb[:,None],p[:,None],flow,self.reset[:,None],self.cache)
        return x[:,0,:512],x[:,0,512:]

    def controls(self):
        return self.graph()


class Log:
    def __init__(self):
        self.steps = []

    def configure(self,decode):
        return decode

    def predict(self,p,features,live,fresh):
        return p

    def observe(self,p,u):
        self.steps.append(torch.stack([a[...,:2].sum(-2) for a in (p,u)],-2))

    def angles(self,trace):
        return torch.stack(self.steps,1).unflatten(0,trace.shape[:2]).cpu().numpy()


@torch.no_grad()
def replay_check(net,data):
    # Compare rolling KV inference with a masked training batch across a wrap and resets.
    w,s,t = data['live'].shape
    before = net(data)[0]
    cache = net.trunk.new_cache(w*s,torch.bfloat16)
    ctl = net.stream(net,w)
    stream = []
    for i in range(t):
        rgb,p,m,r = [data[k].flatten(0,1)[:,i:i+1] for k in ('rgb','patches','motion','fresh')]
        x,_ = net.features(rgb,p,m,r,cache)
        out,_ = ctl(x[:,0],data['live'][:,:,i].flatten(),r[:,0])
        stream.append(out.view(w,s,4,-1))
    after = torch.stack(stream,2)
    err = (before-after).abs()
    if not torch.isfinite(err).all() or err.mean()>.05:
        raise RuntimeError(f'batched/online disagreement {err.mean().item()}')
    return dict(mean=err.mean().item(),peak=err.max().item())


def measures(output,original,data):
    live = data['ticks']>0
    ticks = torch.arange(4,device=live.device) < data['ticks'][...,None]
    def camera(p):
        return (p[...,:2]*ticks[...,None]).sum(-2)
    def axes(p):
        return p[...,0,2:8].unflatten(-1,(2,3)).argmax(-1)
    target = data['action']
    error = (camera(output)-camera(target)).norm(dim=-1)
    changed = (camera(output)-camera(original)).norm(dim=-1)
    key = axes(output)
    valid = live & (target[...,0,2:4]<3).all(-1)
    correct = (key==target[...,0,2:4]).all(-1)
    contact = data['labels'][...,2].gt(0).any(-1) & live
    onset = contact & (~contact.roll(1,2) | data['fresh'])
    fire = (output[...,13]/.7).sigmoid().mean(-1)
    turn = camera(target).norm(dim=-1) > 1.
    align = (camera(output)*camera(target)).sum(-1)>0
    return torch.stack([live.sum(),(error*live).sum(),(changed*live).sum(),
                        valid.sum(),(correct&valid).sum(),((key!=axes(original)).any(-1)&valid).sum(),
                        contact.sum(),(error*contact).sum(),(changed*contact).sum(),
                        (fire*contact).sum(),(fire*(live&~contact)).sum(),onset.sum(),(error*onset).sum(),
                        (turn&contact).sum(),(align&turn&contact).sum()])


def rates(totals):
    n,err,delta,nk,acc,flip,v,ve,vd,shot,quiet,on,oe,turn,align = totals.double().sum(0).tolist()
    result = dict(valid=int(n),deg=err/n,change_deg=delta/n,move=acc/nk,key_flip=flip/nk)
    if v:
        result.update(visible=int(v),visible_error=ve/v,visible_change=vd/v,fire_visible=shot/v,
                      fire_other=quiet/(n-v),onset_error=oe/on,direction=align/max(turn,1))
    return result


def turn_summary(target,pred,visible):
    """Signed progress along the reference direction distinguishes underturn from wrong-way."""
    want = target.norm(dim=-1)
    made = pred.norm(dim=-1)
    along = (target*pred).sum(-1)/want.clamp_min(1e-6)
    out = {}
    for name,use in [('small',(want>1)&(want<=5)),('medium',(want>5)&(want<=15)),
                     ('large',want>15),('turn',want>1)]:
        ok = visible & use
        if not ok.any():
            continue
        out[name] = dict(n=int(ok.sum()),reference=float(want[ok].mean()),predicted=float(made[ok].mean()),
                         projected=float(along[ok].mean()),direction=float((along[ok]>0).float().mean()),
                         fraction=float(along[ok].sum()/want[ok].sum()))
    return out


@torch.no_grad()
def tracking(net):
    from .rl_squad69 import batches,rows
    clips = rows('dev','native')
    stream = []
    for data in batches(zip(clips[::2],clips[1::2])):
        p,_,out = net(data)
        ticks = torch.arange(4,device=p.device)<data['ticks'][...,None]
        def camera(x):
            return (x[...,:2]*ticks[...,None]).sum(-2)
        visible = data['labels'][...,2].gt(0).any(-1)
        # A first frame after a clip cut provides no evidence of when contact began.
        first = visible & ~visible.roll(1,2) & ~data['fresh']
        stream.append((camera(data['action']),camera(p),visible,first,out[...,0].amax(-1)))
    target,pred,visible,first,score = [torch.cat(a).cpu() for a in zip(*stream)]
    positive = score>0
    tp = int((positive&visible).sum())
    return dict(visible=turn_summary(target,pred,visible),first=turn_summary(target,pred,first),
                precision=tp/max(1,int(positive.sum())),recall=tp/max(1,int(visible.sum())))


@torch.no_grad()
def probe(net):
    from .rl_squad69 import batches,rows
    modes = ['normal','swap_dino','swap_plan','frame','no_flow']
    if net.trunk.c.regions:
        modes.append('no_region')
    if net.image.pixels:
        modes.append('swap_rgb')
    if net.read is not None:
        modes += ['swap_read','no_read']
    record = {}
    for source in ('native','human'):
        clips = rows('dev',source)
        half = len(clips)//2
        if half*2!=len(clips):
            raise ValueError('incomplete donor pairs')
        series = {key:[] for key in modes}
        loc = []
        for j,data in enumerate(batches(zip(clips[:half],clips[half:]))):
            if source=='native' and j==0:
                record['parity'] = replay_check(net,data)
            for mode in modes:
                p,_,out = net(data,mode)
                if mode=='normal':
                    original = p
                    if source=='native':
                        grid = out.flatten(0,2)
                        idx = grid[...,0].argmax(1)
                        xy = net.image.centers[idx]+net.image.stride*grid[torch.arange(len(idx),device=idx.device),idx,1:3]
                        truth = data['labels'].flatten(0,2)
                        d = (xy[:,None]-truth[...,:2]).norm(dim=-1)
                        loc.append(d.masked_fill(truth[...,2]<=0,torch.inf).amin(-1))
                series[mode].append(measures(p,original,data))
        record[source] = {k:rates(torch.stack(v)) for k,v in series.items()}
        if loc:
            d = torch.cat(loc)
            d = d[torch.isfinite(d)]
            record['localization'] = dict(within8=float((d<8).float().mean()),median=float(d.median()))
    print('PROBE',net.arm,record,flush=True)
    return record


def timing(fn,n,loops):
    # CUDA device time per batch with a warmed captured visual path.
    for _ in range(5):
        fn()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(loops+1)]
    events[0].record()
    for e in events[1:]:
        fn()
        e.record()
    events[-1].synchronize()
    ms = np.array([a.elapsed_time(b) for a,b in zip(events,events[1:])])
    return dict(batch=n,median=float(np.median(ms)),p95=float(np.percentile(ms,95)),fps=float(n*1000/ms.mean()))


def profile(net,vision,rgb):
    """Same device and inputs. Component replay for attribution, live stream for the total."""
    n = len(rgb)
    eye = Camera(SimpleNamespace(n=n,rgb=rgb),net,vision)
    eye.begin()
    eye.reset.zero_()
    alive = ~eye.reset
    ctl = net.stream(net,n//5)

    def policy():
        h,d = eye.controls()
        return ctl(torch.cat((h,d.bfloat16()),-1),alive,eye.reset)

    for _ in range(32):
        policy()
    times = dict(policy=timing(policy,n,96),visual=timing(eye.controls,n,64))

    def component(key,fn):
        for _ in range(3):
            fn()
        times[key] = timing(capture(fn),n,64)

    component('dino',lambda: vision(rgb).bfloat16())
    component('flow',lambda: eye.motion.live(rgb,eye.reset))
    patches = vision(rgb).bfloat16()
    # Record exactly the tensors used by each block at a full KV window.
    inputs = []
    hooks = [layer.register_forward_pre_hook(lambda module,args: inputs.append(args))
             for layer in net.trunk.blocks]
    try:
        h,_ = eye.step()
    finally:
        for hook in hooks:
            hook.remove()

    def blocks():
        x = inputs[0][0]
        for layer,args in zip(net.trunk.blocks,inputs,strict=True):
            x = layer(x,*args[1:])
        return x

    with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        component('temporal_blocks',blocks)
        component('image_fusion',lambda: net.image(rgb,patches,'normal'))
        if net.read is not None:
            _,dense,aux = net.image(rgb,patches,'normal')
            component('direct',lambda: net.read(h,dense,aux))
    return times


@torch.no_grad()
def run(args,root,arm):
    path = root/arm
    ckpt = load(path/f'{args.steps}.pt')
    if ckpt['arm']!=arm or ckpt['step']!=args.steps:
        raise ValueError('wrong model or step')
    net = Model(arm).cuda().eval()
    net.load_state_dict(ckpt['net'])
    del ckpt
    if args.stage=='tracking':
        result = tracking(net)
        (path/f'tracking{args.steps}.json').write_text(json.dumps(result,indent=2,allow_nan=False))
        print('TRACK',arm,result['visible']['turn'],flush=True)
        return
    if args.stage in ('probe','both'):
        result = probe(net)
        (path/f'probe{args.steps}.json').write_text(json.dumps(result,indent=2,allow_nan=False))
        if args.stage=='probe':
            return
    vision = encoder(VISION)
    if args.stage=='bench':
        from .rl_squad69_data import ROOT
        frames = load(ROOT/'data/dev_native_0.pt')['rgb'][0].flatten(0,1).cuda()
        record = {n:profile(net,vision,frames[:n]) for n in (5,120)}
        (path/f'profile{args.steps}.json').write_text(json.dumps(record,indent=2,allow_nan=False))
        for n,times in record.items():
            print('PROFILE',arm,n,{k:round(v['median'],3) for k,v in times.items()},flush=True)
        return
    bank = load_scenes()
    w = args.worlds
    hud = TeamHUD('cuda')
    with Renderer(TEAM_BUILD/'libeval.so',ASSET,'de_dust2',w*5,backend='optix') as r:
        dm = TeamWorlds(r,bank,w,dm=True,seats=5,spacing=800,reaction=12,inplace=True)
        rd = TeamWorlds(r,bank,w,dm=False,seats=5,inplace=True)
        for mode in args.modes:
            if mode=='no_read' and net.read is None or mode=='no_rgb' and not net.image.pixels:
                continue
            if mode=='no_region' and not net.trunk.c.regions:
                continue
            net.mode = mode
            eye = Camera(dm,net,vision)
            if mode=='normal':
                speed = {}
                for n in (1,5,5*w):
                    small = Camera(SimpleNamespace(n=n,rgb=dm.rgb[:n]),net,vision) if n!=5*w else eye
                    small.begin()
                    small.reset.zero_()
                    speed[n] = timing(small.controls,n,100)
                    del small
                print('VISION',arm,speed,flush=True)
                (path/f'speed{args.steps}.json').write_text(json.dumps(speed,indent=2,allow_nan=False))
            matches = [('dm',STARTS[0])]
            if mode=='normal':
                matches += [('dm',STARTS[1]),('late',681201),('full',681202)]
            for kind,seed in matches:
                file = path/f'{args.steps}_{mode}_{kind}_{seed}.npz'
                if file.exists():
                    with np.load(file,allow_pickle=False) as saved:
                        info = json.loads(str(saved['info']))
                        if (info['kind'],info['seed'],info['worlds'])!=(kind,seed,w):
                            raise ValueError(f'incompatible existing evaluation {file}')
                    continue
                log = Log()
                trace,start,_,stats = play(dm if kind=='dm' else rd,eye,hud,net,kind,seed,probe=log)
                angles = log.angles(trace)
                if not np.isfinite(angles).all():
                    raise RuntimeError('invalid angles')
                np.savez_compressed(file,trace=trace.cpu().numpy(),start=start.cpu().numpy(),
                                    angles=angles,info=json.dumps(stats))
                print('MATCH',arm,mode,stats,flush=True)
            del eye
