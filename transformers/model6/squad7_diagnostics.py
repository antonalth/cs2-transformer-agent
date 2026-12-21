"""Read the same checkpoints on human and native development shards, on CPU."""
import json
from pathlib import Path
import torch

from .squad66 import Joint
from .squad7 import Model7
from .squad7_eval import knots
from .rl_squad7 import build,load


def guesses(p):
    return p[...,0,2:8].unflatten(-1,(2,3)).argmax(-1)


@torch.no_grad()
def probe(net,split,by_tick=False):
    counts = []
    tick_counts = []
    for part in range(4):
        d = load(Path(f'/out/squad69/data/dev_{split}_{part}.pt'))
        for i in range(len(d['ticks'])):
            f = net.features(*(d[k][i].float() if k=='patches' else d[k][i]
                               for k in ('rgb','patches','motion','fresh')))[0][None]
            live,fresh,a,valid = (d[k][i:i+1] for k in ('live','fresh','action','ticks'))
            if isinstance(net,Model7):
                p,_,states,_ = net.sequence(f,live,fresh,a,valid>0)
            else:
                p,_,states = Joint.forward(net,f,live,fresh)
            def feedback(hold):
                # Same causal video, free-run the previous action, deterministic decoding.
                ctl = net.stream(net,1)
                autoreg = []
                for frame in range(f.size(2)):
                    u,_ = ctl(f[0,:,frame],live[0,:,frame],fresh[0,:,frame])
                    axes = u[...,2:8].unflatten(-1,(2,3)).argmax(-1)
                    if hold:
                        axes = axes[:,:1].expand_as(axes)
                    ctl.observe_action(torch.cat((u[...,:2].clamp(-30,30),axes,u[...,8:]>0),-1))
                    autoreg.append(u)
                return torch.stack(autoreg,1)[None]
            use_prev = isinstance(net,Model7) and not net.compact
            q = feedback(True) if use_prev else p
            xy = knots(net,states)[...,0,:2]
            mask = live[:,:,::8]
            target = a[...,0,2:4]
            ok = (valid>0) & (target<3).all(-1)
            eligible = ok & ok.roll(1,2) & ~fresh
            eligible[:,:,0] = False
            hold = (target==target.roll(1,2)).all(-1)
            teacher = (guesses(p)==target).all(-1)
            free = (guesses(q)==target).all(-1)
            if by_tick:
                # Teacher actions can change over four ticks. Live movement is
                # held on the first, which changes both the inputs and the task.
                if not use_prev:
                    raise ValueError('tick probe requires a recurrent model')
                held = a.clone()
                held[...,2:4] = a[...,0:1,2:4]
                same = net.sequence(f,live,fresh,held,valid>0)[0]
                per_tick = feedback(False)
                previous = a[...,2:4].roll(1,2)
                correct = (previous==target[...,None,:]).all(-1)
                tests = torch.stack([(guesses(out)==target).all(-1)
                                    for out in (same,per_tick)],-1)
                scores = torch.cat((correct,tests),-1)
                tick_counts.append(torch.stack([scores[mask].sum(0)
                                                for mask in (eligible,eligible&~hold)]))
            hit = (xy[...,0]>0)&mask
            counts.append(torch.stack([mask.sum(),hit.sum(),*xy[mask].sum(0).unbind(),
                eligible.sum(),(eligible&hold).sum(),(eligible&teacher).sum(),(eligible&free).sum(),
                (eligible&~hold&teacher).sum(),(eligible&~hold&free).sum()]))
    n,m,x,y,k,h,t,f,ts,fs = torch.stack(counts).sum(0).tolist()
    out = dict(forecasts=int(n),forward=m/n,mean_xy=[x/n,y/n],decisions=int(k),repeat=h/k,
               teacher=t/k,self_feedback=f/k,switches=int(k-h),switch_teacher=ts/(k-h),
               switch_self=fs/(k-h))
    if by_tick:
        for label,count,row in zip(('all','switch'),(k,k-h),torch.stack(tick_counts).sum(0)):
            scores = (row.double()/count).tolist()
            out[label] = dict(copy_tick=scores[:4],teacher_held=scores[4],self_per_tick=scores[5])
    return out


def report(root,args):
    result = {}
    base = load(root/'resume.pt')
    for name in args.arms:
        net = build(name,base['net'])
        if name!='base':
            state = load(root/name/f'step{args.until}.pt')
            net.load_state_dict(state['net'])
            del state
        net.max_groups = 4
        net.eval()
        result[name] = {}
        for split in ('human','native'):
            row = probe(net,split,args.suite=='feedback_ticks')
            print(name,split,row,flush=True)
            result[name][split] = row
        del net
    out = root/f'{args.suite}{args.until}.json'
    if out.exists():
        result = {**json.loads(out.read_text()),**result}
    out.with_suffix('.partial').write_text(json.dumps(result,indent=2,allow_nan=False))
    out.with_suffix('.partial').replace(out)
