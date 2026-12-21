"""Read-only CPU diagnostics for G200, using the original 6.9 development shards.

Run from transformers/ with python -m model6.squad69_planner_probe CKPT_DIR DATA OUT.
Use --native with the simulator map, priors, and examples library mounted as in rl.sh.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .executor import relative
from .motion import Motion
from .single import CHANNELS
from .squad66 import Joint, STRIDE, boundaries, compress
from .squad67 import HORIZONS, targets, team_cost
from .squad69 import Model, LARGE
from .teacher import Chunk


def load(path):
    return torch.load(path, weights_only=True, map_location='cpu', mmap=True)


def model(path):
    ck = load(path)
    if ck['arm'] != LARGE:
        raise ValueError('expected a G200 checkpoint')
    with torch.device('meta'):
        net = Model(LARGE)
    net.load_state_dict(ck['net'], strict=True, assign=True)
    return net.eval(), ck['step']


def extract(net, data, i, native):
    d = load(data / f"dev_{'native' if native else 'human'}_{i}.pt")
    if not native:
        feats = [net.features(rgb, patches.float(), motion, fresh)[0]
                 for rgb, patches, motion, fresh in zip(d['rgb'], d['patches'], d['motion'], d['fresh'])]
        return dict(f=torch.stack(feats), **{k:d[k] for k in ('pose','action','live','ticks','fresh','source')})

    # Restore 16 s episodes from contiguous 2 s chunks. Recompute just the boundary motion.
    from .rl_dm_examples import samples
    seed = 690100+i
    assert [list(x) for x in d['source']] == [[seed,w,t,i%2] for w in range(2) for t in range(0,256,32)]
    def pack(v):
        return v.unflatten(0,(2,8)).transpose(1,2).flatten(2,3)
    _, a, r = samples(2,256,seed,bool(i%2),seats=5)
    rec = torch.from_numpy(r).transpose(0,1).unflatten(0,(2,5))
    action = pack(d['action'])
    torch.testing.assert_close(action,torch.from_numpy(a).transpose(0,1).unflatten(0,(2,5)),rtol=0,atol=0)
    fresh = torch.ones_like(rec[...,4], dtype=torch.bool)
    fresh[:,:,1:] = rec[:,:,:-1,4].bool()
    assert torch.equal(fresh.unflatten(-1,(8,32))[...,1:],pack(d['fresh']).unflatten(-1,(8,32))[...,1:])
    motion, rgb, patches = (pack(d[k]) for k in ('motion','rgb','patches'))
    idx = torch.arange(32,256,32)
    pairs = torch.stack([rgb[:,:,idx-1],rgb[:,:,idx]],3).flatten(0,3)
    motion[:,:,idx] = Motion('cpu',grid=True).clip(pairs)[1::2].view(2,5,7,440)
    motion.masked_fill_(fresh[...,None],0)
    feats = []
    for b in range(2):
        feats.append(torch.cat([net.features(rgb[b,j:j+1],patches[b,j:j+1].float(),
                                            motion[b,j:j+1],fresh[b,j:j+1])[0] for j in range(5)]))
    return dict(f=torch.stack(feats),fresh=fresh,live=pack(d['live']),action=action,
                ticks=pack(d['ticks']),labels=pack(d['labels']))


def inputs(d):
    cut = boundaries(d['live'],d['fresh'])
    h = F.pad(d['f'][:,:,:1-STRIDE,:512], (0,0,STRIDE-1,0))
    c = F.pad(cut[:,:,:1-STRIDE], (STRIDE-1,0), value=True).unflatten(2,(-1,STRIDE))
    return compress(h.unflatten(2,(-1,STRIDE)),c), d['live'][:,:,::STRIDE], c.any(-1)


def decode(net,d,z):
    # Reuse the exact one-step lag and discard stale conditioning after each death.
    cut = boundaries(d['live'],d['fresh'])
    new = F.pad(cut[:,:,1:], (0,1)).unflatten(2,(-1,STRIDE))
    ok = (new.int().cumsum(-1)==0).flatten(2)
    use = F.pad(ok[:,:,:-1],(1,0)) & d['live']
    plan = F.pad(z.repeat_interleave(STRIDE,2)[:,:,:-1],(0,0,1,0))
    age = ((torch.arange(use.size(2))-1)%STRIDE+1)/STRIDE
    return net.act(d['f'],plan*use[...,None],(age*use)[...,None])[0]


def donors(d, alive, draw=0):
    # One different same-side demo per squad. Keep each donor stream coherent,
    # including through time, and retain the original availability masks.
    if 'source' not in d:
        return torch.arange(len(alive)) ^ 4, torch.arange(5).expand(len(alive),-1)
    ix, perm = [], []
    for i,src in enumerate(d['source']):
        choices = [j for j,x in enumerate(d['source']) if x[0]!=src[0] and x[4]==src[4]
                   and int(alive[j].all(-1).sum()) >= int(alive[i].any(-1).sum())]
        if not choices:
            raise ValueError('missing a live, same-side donor')
        j = choices[(17*i+5+draw)%len(choices)]
        p = torch.empty(5,dtype=torch.long)
        p[alive[i].any(-1).int().argsort(descending=True)] = alive[j].all(-1).int().argsort(descending=True)
        assert not (alive[i] & ~alive[j,p]).any()
        ix.append(j)
        perm.append(p)
    return torch.tensor(ix), torch.stack(perm)


def memory_read(net,raw,alive,reset):
    """Reconstruct final-group attention from Q, K, RoPE and each layer's real mask."""
    layer_stats = []
    positions = torch.arange(raw.size(2)*5)
    age = (raw.size(2)-1-positions//5)*.5
    self_mask = torch.arange(5)[:,None] == (positions%5)
    active = alive[:,:,-1]
    players = alive.transpose(1,2).flatten(1)

    def observe(block,args):
        x,cos,sin,mask,*_ = args
        c = block.c
        q,k,v = block.qkv(block.norm(x)).unflatten(-1,(-1,c.dim)).transpose(1,2).chunk(3,dim=1)
        def rotate(y):
            a,b = y.chunk(2,-1)
            return torch.cat((a*cos-b*sin,b*cos+a*sin),-1)
        q,k = rotate(block.qnorm(q))[:,:,-5:],rotate(block.knorm(k))
        allow = mask[:,:,-5:]
        score = (q @ k.transpose(-1,-2)) / c.dim**.5
        weight = score.masked_fill(~allow,-torch.inf).softmax(-1)
        torch.testing.assert_close(weight@v,F.scaled_dot_product_attention(q,k,v,attn_mask=allow),
                                   atol=1e-5,rtol=1e-4)
        w = weight.transpose(1,2)[active]
        peer = (~self_mask)[None].expand(len(raw),-1,-1)[active]
        available = players[:,None,:].expand(-1,5,-1)[active]
        joint = w[:,c.heads//2:]
        def mass(mask):
            return (joint*mask[:,None]).sum(-1).mean(0).tolist()
        layer_stats.append(dict(other_alive=mass(peer & available),
                                other_dead=mass(peer & ~available),
                                age_s=(w@age).mean(0).tolist(),
                                at_least_4s=w[...,age>=4].sum(-1).mean(0).tolist()))
    hooks = [layer.register_forward_pre_hook(observe) for layer in net.planner.layers]
    try:
        net.plan_group(raw,alive,reset,True)
    finally:
        for hook in hooks:
            hook.remove()
    return layer_stats


def repeat_swaps(net,d,p,z,raw,alive,reset,paths,prob):
    """Paired movement comparison. Resample whole series, conditional on the donor pool."""
    keys = (d['ticks']>0) & (d['action'][...,0,2:4]<3).all(-1)
    keys[:,:,0] = False
    def moves(a):
        return a[...,0,2:8].unflatten(-1,(2,3)).argmax(-1)
    def correct(a):
        return (moves(a)==d['action'][...,0,2:4]).all(-1)
    sources = [x[0] for x in d['source']]
    series = sorted(set(sources))
    membership = np.equal.outer(series,sources).astype(float)
    draws = np.random.default_rng(42).integers(0,len(series),(20000,len(series)))
    def paired(x):
        count = membership@keys.sum((1,2)).numpy()
        diff = membership@((x*keys).sum((1,2))).numpy()
        ci = np.quantile(diff[draws].sum(1)/count[draws].sum(1),[.025,.975])
        return [float(diff.sum()/count.sum()),*ci.tolist()]
    def delta(a):
        return correct(p).float()-correct(a).float()
    off = net.act(d['f'],torch.zeros_like(d['f'][...,:158]),torch.zeros_like(d['f'][...,:1]))[0]
    changes,flips = [],[]
    for draw in range(6):
        ix,perm = donors(d,alive,draw)
        replacement = raw[ix[:,None],perm]
        parts = []
        for seat in range(5):
            mix = replacement.clone()
            mix[:,seat] = raw[:,seat]
            parts.append(net.plan_group(mix,alive,reset,True)[:,seat])
        alt = decode(net,d,torch.stack(parts,1))
        changes.append(delta(alt))
        flips.append(float((moves(p)!=moves(alt)).any(-1)[keys].float().mean()))
    forced = []
    for offset in (1,2):
        alt = z.clone()
        idx = (prob.argmax(-1)+offset)%3
        path = paths.gather(3,idx[:,None,:,None,None,None].expand(-1,5,-1,1,3,2)).squeeze(3)
        alt[...,152:] = path.flatten(-2)*alive[...,None]
        forced.append(float((moves(p)!=moves(decode(net,d,alt))).any(-1)[keys].float().mean()))
    return dict(correct_minus_no_plan=paired(delta(off)),
                correct_minus_swaps=paired(torch.stack(changes).mean(0)),
                per_swap_gain=[paired(x)[0] for x in changes],swapped_flips=flips,forced_route_flips=forced)


def truncated(net, raw, alive, reset, n):
    # Discard earlier groups completely, including their effects on retained keys.
    def windows(x):
        return x.unfold(2,n,1).movedim(-1,3).transpose(1,2).flatten(0,1)
    args = [windows(x) for x in (raw,alive,reset)]
    out = [net.plan_group(*batch,True)[:,:,-1] for batch in zip(*(x.split(48) for x in args))]
    return torch.cat(out).unflatten(0,(len(raw),-1)).transpose(1,2)


def action_stats(d, p, ref, eligible):
    y = d['action']
    ticks = (torch.arange(4)<d['ticks'][...,None]) & eligible[...,None]
    valid = ticks[...,0]
    keys = valid & (y[...,0,2:4]<3).all(-1)
    def axes(q):
        return q[...,0,2:8].unflatten(-1,(2,3)).argmax(-1)
    def aim(q):
        return (q[...,:2]*ticks[...,None]).sum(-2)
    def mean(x,mask=valid):
        return float(x[mask].float().mean())
    correct = (axes(p)==y[...,0,2:4]).all(-1)
    flips = (axes(p)!=axes(ref)).any(-1)
    base = Chunk.action_loss(p.split(CHANNELS,-1),y[...,:2],y.long(),ticks)
    return dict(n=int(valid.sum()),keys=int(keys.sum()),move=mean(correct,keys),
                flip=mean(flips,keys),bc=float(base),turn_error=mean((aim(p)-aim(y)).norm(dim=-1)),
                turn_change=mean((aim(p)-aim(ref)).norm(dim=-1)),
                fire_change=mean(((p[...,13]/.7).sigmoid()-(ref[...,13]/.7).sigmoid()).abs(),ticks))


def positions(z):
    near = z[...,128:152].unflatten(-1,(4,6))
    xy = torch.cat((near[...,:2],z[...,152:].unflatten(-1,(3,2))),-2)
    return xy * z.new_tensor([95,170,235,280,450,700,900])[:,None],near[...,3:]


def by_time(x, mask):
    return [float(a[m].float().mean()) for a,m in zip(x.unbind(-1),mask.unbind(-1))]


def routes(net,z,alive,goal,valid):
    logits,paths = net.candidates(z[...,:128],alive)
    raw = F.smooth_l1_loss(paths,goal.unsqueeze(3).expand_as(paths),beta=.25,reduction='none').mean(-1)
    count = valid.sum((1,3))
    cost = (raw*valid.unsqueeze(3)).sum((1,4))/count.clamp_min(1)[...,None]
    who = cost.argmin(-1)
    chosen = logits.argmax(-1)
    ok = count>0
    _,_,acc = team_cost(logits,paths,goal,valid)
    torch.testing.assert_close(acc, (chosen[ok]==who[ok]).float().mean())
    prob = logits.softmax(-1)
    def dist(v):
        return F.one_hot(v[ok],3).float().mean(0).tolist()
    def gather(idx):
        return paths.gather(3,idx[:,None,:,None,None,None].expand(-1,5,-1,1,3,2)).squeeze(3)
    torch.testing.assert_close(gather(chosen)[alive],z[...,152:].unflatten(-1,(3,2))[alive])
    scale = z.new_tensor([450.,700.,900.])
    def error(x):
        return by_time((x-goal).norm(dim=-1)*scale,valid)
    jumps = ok[:,1:] & ok[:,:-1]
    result = dict(team_groups=int(ok.sum()), accuracy=float(acc),selected=dist(chosen),winner=dist(who),
                  top_confidence=float(prob[ok].max(-1).values.mean()),
                  change=float((chosen[:,1:]!=chosen[:,:-1])[jumps].float().mean()),
                  selected_error=error(gather(chosen)),oracle_error=error(gather(who)),
                  soft_error=error((paths*prob[:,None,:,:,None,None]).sum(3)),
                  fixed_errors=[error(paths[:,:,:,j]) for j in range(3)],
                  candidate_distance=[by_time(paths[:,:,:,j].norm(dim=-1)*scale,valid) for j in range(3)],
                  candidate_right=[by_time(paths[:,:,:,j,:,1]*scale,valid) for j in range(3)])
    return result, paths, prob, who


def probe(net,d,out,detail=False):
    human = 'pose' in d
    raw,alive,reset = inputs(d)
    f,live,fresh = d['f'],d['live'],d['fresh']
    p,_,z = Joint.forward(net,f,live,fresh)
    torch.testing.assert_close(z,net.plan_group(raw,alive,reset,True))
    torch.testing.assert_close(p,decode(net,d,z))
    # Check that reshuffling seat indices and future inputs has no material effect.
    perm = [3,0,1,4,2]
    moved = net.plan_group(raw[:,perm],alive[:,perm],reset[:,perm],True)
    check = (moved-z[:,perm]).abs().max()
    half = raw.size(2)//2
    past = net.plan_group(raw[:,:,:half],alive[:,:,:half],reset[:,:,:half],True)
    causal = (past-z[:,:,:half]).abs().max()
    if max(causal,check) > .003:
        raise ValueError(f'causality or equivariance failed {causal} {check}')
    result = dict(permute_max=float(check),causal_max=float(causal),actions={},forecast={})
    if detail:
        result['memory'] = memory_read(net,raw,alive,reset)
    # Hold the ego trunk and executor inputs constant. Only swap the planner inputs.
    ix,perm = donors(d,alive)
    donor = raw[ix[:,None],perm]
    changed = {}
    for test in ('others','self'):
        parts = []
        for j in range(5):
            keep = (torch.arange(5)==j) == (test=='others')
            mix = torch.where(keep[None,:,None,None],raw,donor)
            parts.append(net.plan_group(mix,alive,reset,True)[:,j])
        changed[test] = torch.stack(parts,1)
    changed['personal'] = net.plan_group(raw,alive,reset,False)
    for n in ([1] if human else [1,4,8,16]):
        trunc = z.clone()
        trunc[:,:,n-1:] = truncated(net,raw,alive,reset,n)
        changed[f'last_{n}'] = trunc
    eligible = torch.ones_like(live)
    eligible[:,:,:1 if human else 128] = False
    result['actions']['normal'] = action_stats(d,p,p,eligible)
    if human:
        xyz,look,goal,valid = targets(d['pose'],z.size(2))
        ref = torch.cat((xyz[...,:2]*z.new_tensor([95,170,235,280])[:,None],
                         goal*z.new_tensor([450,700,900])[:,None]),-2)
        original,_ = positions(z)
        pose = d['pose'][:,:,::8][:,:,:z.size(2)]
        pitch = -pose[...,4].deg2rad()
        hold = torch.stack((pitch.cos(),torch.zeros_like(pitch),pitch.sin()),-1)
        result.update(demos=len(set(x[1] for x in d['source'])),series=len(set(x[0] for x in d['source'])),
                      clips=len(live),n=valid.sum((0,1,2)).tolist(),stationary=by_time(ref.norm(dim=-1),valid),
                      hold_view=by_time((hold[...,None,:]*look).sum(-1).clamp(-1,1).acos().rad2deg(),valid[...,:4]))
        result['modes'],paths,prob,winner = routes(net,z,alive,goal,valid[...,4:])
        if detail:
            result['repeat'] = repeat_swaps(net,d,p,z,raw,alive,reset,paths,prob)
        changed['next_mode'] = z.clone()
        alt = (prob.argmax(-1)+1)%3
        alt = paths.gather(3,alt[:,None,:,None,None,None].expand(-1,5,-1,1,3,2)).squeeze(3)
        changed['next_mode'][...,152:] = alt.flatten(-2)*alive[...,None]
        pred = {}
        for label,plan in [('normal',z),*changed.items()]:
            xy,view = positions(plan)
            pred[label] = xy
            angle = (view*look).sum(-1).clamp(-1,1).acos().rad2deg()
            result['forecast'][label] = dict(error=by_time((xy-ref).norm(dim=-1),valid),
                predicted=by_time(xy.norm(dim=-1),valid),shift=by_time((xy-original).norm(dim=-1),valid),
                angle=by_time(angle,valid[...,:4]))
            if label == 'normal':
                def angular(v):
                    return (hold[...,None,:]*v).sum(-1).clamp(-1,1).acos().rad2deg()
                turn = angular(look)
                for name,subset in [('small_view',turn<=10),('large_view',turn>30)]:
                    ok = subset & valid[...,:4]
                    result[name] = dict(n=ok.sum((0,1,2)).tolist(),true=by_time(turn,ok),
                                        predicted=by_time(angular(view),ok),error=by_time(angle,ok))
        # Privileged velocity control, last 250 ms, evaluated after cold start.
        prev = d['pose'][:,:,torch.arange(1,z.size(2))*8-4]
        vel = -relative(pose[:,:,1:],prev)[...,:2]*4
        constant = vel[...,None,:]*z.new_tensor(HORIZONS)[:,None]/16
        late = valid[:,:,1:]
        result['warm'] = dict(n=late.sum((0,1,2)).tolist(),still=by_time(ref[:,:,1:].norm(dim=-1),late),
            velocity=by_time((constant-ref[:,:,1:]).norm(dim=-1),late),
            normal=by_time((original[:,:,1:]-ref[:,:,1:]).norm(dim=-1),late))
        torch.save(dict(**pred,ref=ref,valid=valid,pose=d['pose'],source=d['source'],prob=prob,
                        paths=paths,winner=winner,donors=ix),out)
    for name,s in [('no_route',slice(152,None)),('no_near',slice(128,152)),
                   ('no_geometry',slice(128,None)),('no_latent',slice(0,128))]:
        changed[name] = z.clone()
        changed[name][...,s] = 0
    for name,value in changed.items():
        result['actions'][name] = action_stats(d,decode(net,d,value),p,eligible)
    result['actions']['no_plan'] = action_stats(d,net.act(f,torch.zeros_like(f[...,:158]),
                                                          torch.zeros_like(f[...,:1]))[0],p,eligible)
    return result


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints',type=Path)
    parser.add_argument('data',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--tags',nargs='+',default=['bc001','bc010_stable','bc010'])
    parser.add_argument('--native',action='store_true')
    parser.add_argument('--cached',action='store_true',help='Use previously extracted feature shards')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    for tag in args.tags:
        net,step = model(args.checkpoints/(tag+'.pt'))
        for native in range(1+int(args.native and tag=='bc010')):
            key = 'native' if native else tag
            parts = []
            for i in range(4):
                path = args.out/f'{key}_{i}.pt'
                if not args.cached:
                    torch.save(extract(net,args.data,i,native),path)
                parts.append(load(path))
            d = {k:sum([a[k] for a in parts],[]) if k=='source' else torch.cat([a[k] for a in parts])
                 for k in parts[0]}
            result = probe(net,d,args.out/f'{key}_paths.pt',tag=='bc010')
            result.update(checkpoint=tag,step=step)
            print(key,step,result['actions']['normal'])
            (args.out/f'{key}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
