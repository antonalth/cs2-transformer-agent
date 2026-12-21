"""Short Dust II screen of the proposed shared sensory policy."""
import argparse
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import squad69_stream as feed
from .motion import Motion
from .rl_dm_examples import samples, annotations
from .sound_events import Scene, Live, replay_events
from .quick_sensory import ARMS, build, predict
from .squad69 import spatial_loss
from .squad69_long import imitation
from .squad7 import geometry, position_scale

SEED = 87931
T = feed.NATIVE
CACHE = Path('/pilot')
TRAIN, DEV = 256, 48
OUT = Path('/out/squad7')


def local_flow(rgb, fresh, size, stride):
    """Local phase correlation. Align crop centers to the stride-eight grid."""
    gray = rgb.float().mean(-1)
    window = torch.hann_window(size, periodic=False, device=gray.device)
    crops = gray.unfold(1, size, stride).unfold(2, size, stride)
    n, h, w = crops.shape[:3]
    spec = torch.fft.rfft2((crops-crops.mean((-2,-1),keepdim=True))*torch.outer(window,window))
    f = Motion.pair(spec.flatten(0,2), spec.roll(1,0).flatten(0,2)).view(n,h,w,8)
    f = torch.cat([f[...,:2],f[...,6:7]],-1).masked_fill(fresh[:,None,None,None],0.)
    y,x = torch.meshgrid(torch.arange(30,device=gray.device),torch.arange(40,device=gray.device),indexing='ij')
    g = torch.stack([2*(c*8+4-size/2)/stride/(limit-1)-1
                     for c,limit in [(x,w),(y,h)]],-1)
    return F.grid_sample(f.movedim(-1,1),g.expand(n,-1,-1,-1),padding_mode='border',
                         align_corners=True).movedim(1,-1)


def flow(rgb, fresh):
    parts = []
    for i in range(0,len(rgb),32):
        j = max(0,i-1)
        parts.append(torch.cat([local_flow(rgb[j:i+32],fresh[j:i+32],*cfg)[i-j:]
                                for cfg in ((32,16),(24,8))],-1).bfloat16())
    return torch.cat(parts)


def pack(data, pose, truth=None):
    (rgb,p,m,cut,idx,pcm,live,fresh),valid,a,_ = data
    if idx is None:
        idx = torch.arange(len(rgb),device=rgb.device)
    values = dict(rgb=rgb,patches=p,motion=m,flow=flow(rgb,cut),idx=idx,
                  pcm=pcm,live=live,fresh=fresh,action=a,pose=pose,
                  ticks=valid if truth is not None else valid.int()*4)
    if truth is not None:
        values['truth'] = truth
    return {k:v.contiguous().cpu() for k,v in values.items()}


def store(path, value):
    tmp = path.with_suffix('.partial')
    torch.save(value,tmp)
    tmp.replace(path)


@torch.no_grad()
def prepare(rank):
    rows = json.loads((feed.ROOT/'index.json').read_bytes())
    front = feed.Frozen()
    start = time.monotonic()
    with feed.Renderer(feed.TEAM_BUILD/'libeval.so',feed.ASSET,'de_dust2',T*5,backend='optix') as renderer:
        on = feed.Online(front,rows['roads'],renderer)
        on.switch('de_dust2')
        try:
            for split,count,per in [('dev',DEV,24),('train',TRAIN,8)]:
                pool = [r for r in rows['items'] if r['map']=='de_dust2' and r['split']==split]
                random.Random(SEED).shuffle(pool)
                assert len(pool)>=count//per, (len(pool),split)
                for d in range(rank,count//per,4):
                    r = pool[d]
                    source = feed.load_replay(r,0)
                    demo = source[0]
                    table = replay_events(demo.sha,True)
                    choices = [c for c in r['clips'] if c[1]-c[0]>=T and len(c[3])==5]
                    rng = random.Random(SEED+int(demo.sha[:8],16))
                    rng.shuffle(choices)
                    j = 0
                    for lo,hi,stop,seats,_ in choices:
                        start_frame = rng.randint(lo,hi-T)
                        end = start_frame+T
                        n = int(demo.valid[start_frame:end,seats].all(-1).sum())
                        if n<200:
                            continue
                        clip = (start_frame,end,stop,seats,n)
                        k = d*per+j
                        seed = SEED+k+(100000 if split=='dev' else 0)
                        path = CACHE/f'{split}{k}.pt'
                        j += 1
                        if not path.exists():
                            h = feed.read_clip(source,clip)
                            pcm = Scene(demo.map,seed=seed).replay(demo,clip,source[3],table=table)
                            hz = on.human((*h,torch.from_numpy(pcm)))
                            human = pack(hz,hz[-1])
                            states,a,rec,ticks = samples(1,T,seed,bool(k%2),seats=5,sound=True)
                            truth = annotations(states,rec,seats=5)
                            sound = Live(seed=seed).clip(states[:,0],ticks[:,0]).reshape(-1,2,1500)
                            bz = on.bot([torch.from_numpy(z.copy()) for z in (states[:,0],a,rec,truth,sound)])
                            pose = on.native.select(on.native.scan()).transpose(0,1).contiguous()
                            native = pack(bz,F.pad(pose,(0,0,0,36)),bz[-1])
                            store(path,dict(human=human,native=native,sha=demo.sha,frame=start_frame,seed=seed))
                        if j==per:
                            break
                    assert j==per,(j,r['sha'])
                    print(rank,split,d,round(time.monotonic()-start,1),flush=True)
        finally:
            on.close()


def batch(split,k,pair=None):
    if pair is None:
        pair = torch.load(CACHE/f'{split}{k}.pt',map_location='cpu',weights_only=True,mmap=True)
    h,b = pair['human'],pair['native']
    # Unpack only at the GPU. Live human frames are contiguous per seat until death.
    indices = torch.cat((h['idx'],b['idx']+5*T)).cuda()
    data = {}
    for key in ('rgb','patches','motion','flow','pcm'):
        first,second = h[key].cuda(non_blocking=True),b[key].cuda(non_blocking=True)
        out = first.new_zeros(10*T,*first.shape[1:])
        out.index_copy_(0,indices[:len(first)],first)
        out[5*T:].copy_(second)
        data[key] = out
    for key in ('live','fresh','action','ticks'):
        data[key] = torch.stack([h[key],b[key]]).cuda(non_blocking=True)
    data['truth'] = b['truth'].flatten(0,1).cuda(non_blocking=True)
    data['pose'] = torch.stack([u['pose'][:,:T+36,:9] for u in (h,b)]).cuda(non_blocking=True)
    return data


def compute(net,d):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        p,z,aux = predict(net,d)
    aux = aux.reshape(-1,1200,4)[5*T:].float()
    ticks = torch.arange(4,device='cuda')<d['ticks'][...,None]
    h,b = [imitation(p[i],d['action'][i],ticks[i])[0] for i in range(2)]
    spatial = spatial_loss(net.image,aux,d['truth'])
    hp = net.losses(z[:1].float(),None,d['pose'][:1])[0]
    bp = net.losses(z[1:].float(),None,d['pose'][1:],fresh=d['fresh'][1:])[0]
    loss = h+b+.35*(hp+bp)+.5*spatial
    return loss,torch.stack([loss,h,b,hp,bp,spatial]).detach(),p,z,aux


def errors(net,d,p,z,aux):
    # Return numerators and sample counts so short human lives get the correct weight.
    stats = {}
    def metric(name,values,mask):
        stats[name] = torch.stack([(values.float()*mask).sum(),mask.sum()])
    xyz,look,_ = net.forecast7(z.float())
    target,view,_,valid,_ = geometry(d['pose'],z.size(2))
    _,_,_,mask,_ = geometry(d['pose'],z.size(2),d['fresh'])
    valid[1] = mask[1]
    dist = ((xyz-target)*position_scale(xyz)).norm(dim=-1)
    for i,src in enumerate(('human','bot')):
        out,a = p[i],d['action'][i]
        ok = torch.arange(4,device='cuda')<d['ticks'][i,...,None]
        use = ok & (a[...,2:4]<3).all(-1)
        moves = torch.stack([out[...,2:5].argmax(-1),out[...,5:8].argmax(-1)],-1)
        metric(src+'_move',(moves==a[...,2:4]).all(-1),use)
        active = (a[...,2:4]!=0).any(-1)
        metric(src+'_active_move',(moves==a[...,2:4]).all(-1),use & active)
        turn = (a[...,:2]*ok[...,None]).sum(-2)
        pred = (out[...,:2]*ok[...,None]).sum(-2)
        err = (turn-pred).norm(dim=-1)
        metric(src+'_angle',err,ok.any(-1))
        large = ok.any(-1) & (turn.norm(dim=-1)>5)
        metric(src+'_turn5',err,large)
        metric(src+'_turn5_zero',turn.norm(dim=-1),large)
        metric(src+'_turn5_cos',F.cosine_similarity(turn,pred,dim=-1),large)
        fire = (a[...,9]>0)&ok
        shot = (out[...,13]>0)&ok
        metric(src+'_fire_recall',shot,fire)
        metric(src+'_fire_precision',fire,shot)
        for j in (7,31):
            metric(src+'_path'+str(j+1),dist[i,...,j],valid[i,...,j])
            metric(src+'_stationary'+str(j+1),(target[i]*position_scale(xyz)).norm(dim=-1)[...,j],
                   valid[i,...,j])
    # Visible point proxy used by the simulator dataset, with subcell corrections.
    y = d['truth']
    use = (y[...,2]>0).any(-1)
    peak = aux[...,0].argmax(-1)
    at = aux[torch.arange(len(aux),device='cuda'),peak]
    loc = net.image.centers[peak]+net.image.stride*at[:,1:3]
    diff = (loc[:,None]-y[...,:2]).norm(dim=-1).masked_fill(y[...,2]<=0,1e4).amin(-1)
    metric('bot_hit8',diff<=8,use)
    score = at[...,0]
    metric('bot_present',score>0,use)
    metric('bot_false',score>0,~use)
    return stats


def log(root,event,**vals):
    rec = dict(event=event,arm=root.name,**vals)
    msg = json.dumps(rec,allow_nan=False)
    print(msg,flush=True)
    with (root/'events.jsonl').open('a') as f:
        print(msg,file=f)


@torch.no_grad()
def evaluate(net,root,i,count,mode='normal',reference=None,*,split='dev',batches=None):
    net.eval()
    net.mode = mode
    vals,rows = [],[]
    if batches is None:
        batches = (batch(split,k) for k in range(count))
    for k,d in enumerate(batches):
        if mode=='silence':
            d['pcm'].zero_()
        if mode=='no_motion':
            d['motion'].zero_()
            d['flow'].zero_()
        _,stats,p,z,aux = compute(net,d)
        vals.append(stats)
        scores = errors(net,d,p,z,aux)
        if reference is not None:
            if mode=='normal':
                reference.append(p.detach().clone())
            else:
                # The exact same observed states and labels, changed inference only.
                for j,src in enumerate(('human','bot')):
                    valid = torch.arange(4,device='cuda')<d['ticks'][j,...,None]
                    delta = p[j]-reference[k][j]
                    distance = (delta[...,:2]*valid[...,None]).sum(-2).norm(dim=-1)
                    flip = torch.stack([p[j,...,a:a+3].argmax(-1)!=reference[k][j,...,a:a+3].argmax(-1)
                                        for a in (2,5)]).any(0)
                    scores[src+'_key_flip'] = torch.stack([(flip & valid).sum(),valid.sum()])
                    scores[src+'_mouse_change'] = torch.stack([distance.sum(),valid.any(-1).sum()])
        rows.append(torch.stack(list(scores.values())))
    table = torch.stack(rows).cpu().numpy()
    assert len(rows)==count
    np.savez(root/f'{split}-{i}-{mode}.npz',**dict(zip(scores,table.transpose(1,0,2))))
    a,b = table.sum(0).T
    summary = {k:round(float(v),5) for k,v in zip(scores,a/b.clip(min=1))}
    log(root,split,step=i,count=count,mode=mode,loss=torch.stack(vals).mean(0).tolist(),**summary)
    net.mode = 'normal'
    net.train()


def train(args,rank):
    arm = ARMS[rank]
    root = OUT/args.name/arm
    root.mkdir(exist_ok=False,parents=True)
    net = build(arm,args.seed).cuda().train()
    groups = {}
    for n,p in net.named_parameters():
        rate = 0.0001 if n.startswith('planner.') else 0.0004
        groups.setdefault((rate,.05 if p.ndim>1 else 0.),[]).append(p)
    opt = torch.optim.AdamW([dict(params=g,peak=lr,lr=lr,weight_decay=wd)
                             for (lr,wd),g in groups.items()],betas=(.9,.95),fused=True)
    log(root,'start',config=vars(args),params=sum(p.numel() for p in net.parameters()))
    order = []
    rng = random.Random(args.seed)
    while len(order)<args.steps:
        order += rng.sample(range(TRAIN),TRAIN)
    start = time.monotonic()
    recent = []
    for i,k in enumerate(order[:args.steps],1):
        frac = i/args.steps
        mult = min(1.,.1+.9*i/40,max(.1,1.-.9*(frac-.8)/.2))
        for g in opt.param_groups:
            g['lr'] = g['peak']*mult
        opt.zero_grad(set_to_none=True)
        d = batch('train',k)
        loss,stats,*_ = compute(net,d)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        recent.append(torch.cat([stats,norm.detach().reshape(1)]))
        del d,loss,_
        if i in (1,5,20) or i%50==0 or i==args.steps:
            vals = torch.stack(recent).mean(0).tolist()
            duration = time.monotonic()-start
            log(root,'fit',step=i,ms=round(duration*1e3/len(recent),2),loss=vals,
                gb=round(torch.cuda.max_memory_allocated()/1e9,2))
            recent = []
            start = time.monotonic()
        if i in (1,128,256,512,1024,args.steps) or i%512==0:
            evaluate(net,root,i,DEV if i>=256 or i==args.steps else 8)
            if i>=256 or i==args.steps:
                store(root/f'step{i}.pt',dict(net=net.state_dict(),arm=arm,step=i,seed=args.seed))
            if not recent:
                start = time.monotonic()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['prepare','train','live','check','audit','ref'])
    parser.add_argument('--steps',type=int,default=1280)
    parser.add_argument('--name',default='pilot01')
    parser.add_argument('--seed',type=int,default=SEED)
    parser.add_argument('--blocks',nargs='+',type=int,default=[71,72,73,74])
    parser.add_argument('--mode',default='normal')
    parser.add_argument('--stereo',action='store_true',required=True)
    args = parser.parse_args()
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.stage=='prepare':
            prepare(rank)
        elif args.stage=='train':
            assert args.name.isidentifier()
            train(args,rank)
        elif args.stage in ('live','check','audit','ref'):
            from .quick_play import run
            run(args,rank)
