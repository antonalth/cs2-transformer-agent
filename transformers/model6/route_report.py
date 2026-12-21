"""Paired verification of long-context navigation and matched 24-player simulator matches."""
import json
import hashlib
from pathlib import Path
import numpy as np
import torch

from . import rl_dm_style as style, rl_dm_habits as habits
from .executor import wrap
from .executor_report import bootstrap
from .mixed import native_labels
from .rl_dm_score import ffa_counts
from .rl_dm_routes import ROUTES, cell, chains, load_routes, progress
from .routes import FAMILIES, Routes, decode, future, tokens
from .route_dm import SEEDS, WORLDS, TRIALS, BASE, ABLATIONS, PPO_TRIALS
from .slow_report import describe, load, scores


def inventory(root):
    seen = set()
    sizes = {}
    for split in ('train','dev','test'):
        names = sum([load(root/f'{split}{g}.pt')['names'] for g in range(4)],[])
        groups = set(n[0] for n in names)
        if seen & groups:
            raise RuntimeError('overlapping series')
        seen |= groups
        next_tick = {}
        for series,sha,tick,rnd,slot in sorted(names):
            key = sha,rnd,slot
            if tick < next_tick.get(key,tick):
                raise RuntimeError('overlapping clips')
            next_tick[key] = tick+4096
        sizes[split] = dict(series=len(groups),clips=len(names),hours=len(names)*64/3600)
    return sizes


def navigation(root,split):
    base = load(root/f'{split}_mean.pt')
    ref = base['ref']
    ci = bootstrap(base['series'])
    human = wrap(ref[:,:65,3:].diff(dim=1)).norm(dim=-1).sum(1)/4
    out = dict(count=len(ref),series=len(set(base['series'])),human_angle_rate=float(human.mean()),
               distance=float(ref[:,:65,:2].diff(dim=1).norm(dim=-1).sum(1).mean()),
               cases={},paired={})
    rows = {}
    count = 0
    for name in FAMILIES:
        p = load(root/f'{split}_{name}.pt')
        if (p['digests']!=base['digests'] or p['series']!=base['series'] or
                not torch.equal(ref,p['ref']) or p['arm']!=name):
            raise ValueError('changed start conditions')
        for mode,row in p['results'].items():
            key = name+'/'+mode if mode not in ('previous','previous4','oracle','visual') else mode
            rows[key] = scores(row)
            stats = describe(row,ref)
            if '/' not in key:
                for k in ('changed_keys','first_keys','first_mouse'):
                    del stats[k]
            out['cases'][key] = stats
            count += len(ref)
    out['trials'] = count
    for a,row in rows.items():
        bases = ['previous','previous4','visual','oracle','mean/mode','mean/fixed']
        if '/' in a:
            prefix = a.split('/')[0]+'/'
            bases += [prefix+k for k in ('mode','four','thirty','draw','second','epoch8')]
        for b in bases:
            if b in rows and a!=b:
                out['paired'][a+' - '+b] = {k:ci(x,rows[b][k]) for k,x in row.items()}
    return out


@torch.no_grad()
def memory_probe(net,x,p,routes):
    """Keep the takeover frame fixed. Remove progressively more of the prefix."""
    data = {}
    idx = torch.arange(len(x))
    top = p.argmax(-1)
    chosen = routes[idx,top]
    for seconds in (0,1,2,4,8,16,30):
        tail = x[:,-(2*seconds+1):].clone()
        # The first truncated token must not include features from the dropped half-second.
        tail[:,0,512:] = 0
        state = net.policy(tail[:,:-1])[1] if seconds else None
        logits,bank,_,_ = net(tail[:,-1:],state)
        q = (logits[:,0]/.85).softmax(-1)
        alternative = q.argmax(-1)
        path = decode(bank[idx,0,alternative])
        delta = (path[...,:2]-chosen[...,:2]).norm(dim=-1).mean(-1)
        data[str(seconds)] = dict(route_change=float(delta.mean()),
            above_32=float((delta>32).float().mean()),
            changed_index=float((top!=alternative).float().mean()),
            tv=float(.5*(p-q).abs().sum(-1).mean()))
    return data


@torch.no_grad()
def distribution(root,split):
    """Illustrate full-scene conditional distributions before any takeover."""
    examples,poses = [],[]
    for gpu in range(4):
        data = load(root/f'{split}{gpu}.pt')
        examples.append(tokens(data['h'][:,:968]))
        poses.append(future(data['pose'][:,960:],64)[:,0])
    x,ref = torch.cat(examples),torch.cat(poses)
    summary,all_samples = {},{}
    for arm,k in FAMILIES.items():
        net = Routes(arm).eval()
        net.load_state_dict(load(root/f'{arm}.pt')['state'])
        # The same demonstration prefix and current frame for every head.
        _,state = net.policy(x[:,:-1])
        logits,bank,_,_ = net(x[:,-1:],state)
        p = (logits[:,0]/.85).softmax(-1)
        routes = decode(bank[:,0])
        if arm=='mix':
            # Only the horizontal projection is needed to inspect each draw.
            def xy(v):
                return v[...,[1,0]].round().int().tolist()
            display = {'logits':logits[:,0].round(decimals=5).tolist(),
                       'routes':xy(routes),'human':xy(ref)}
            (root/f'{split}-choices.json').write_text(json.dumps(display,separators=(',',':'))+'\n')
        err = (routes[...,:2]-ref[:,None,:,:2]).norm(dim=-1).mean(-1)
        prob,idx = p.topk(min(k,3))
        top = routes[torch.arange(len(x))[:,None],idx]
        all_samples[arm] = prob,top
        summary[arm] = dict(retained_seconds=memory_probe(net,x,p,routes),
            top_probability=float(prob[:,0].mean()),
            effective_choices=float((-(p*p.clamp_min(1.e-10).log()).sum(1)).exp().mean()),
            expected_error=float((p*err).sum(1).mean()),
            mode_error=float(err.gather(1,idx[:,:1]).mean()),
            best_of_three=float(err.gather(1,idx).min(1).values.mean()))
    # Median top-two endpoint separation among ambiguous scenes. The target
    # path is never used to select the example or choose a route online.
    prob,top = all_samples['mix']
    idx = (prob[:,1]>.15).nonzero().flatten()
    if not len(idx):
        idx = torch.arange(len(x))
    spread = (top[idx,0,-1,:2]-top[idx,1,-1,:2]).norm(dim=-1)
    i = int(idx[spread.argsort()[len(idx)//2]])
    sample = {name:dict(prob=prob[i].tolist(),paths=paths[i].tolist())
              for name,(prob,paths) in all_samples.items()}
    return dict(stats=summary,index=i,reference=ref[i].tolist(),heads=sample)


def paths(pose,valid,library):
    """Count uninterrupted, ordered four-cell paths and those seen in >=3 training demos."""
    xy = pose[...,:2]
    live = valid & (np.linalg.norm(np.diff(xy,axis=0),axis=-1)<=32)
    keep = np.pad(live,((1,0),(0,0))) | np.pad(live,((0,1),(0,0)))
    _,lane,key = chains(cell(np.where(keep[...,None],xy,0.)),live)
    known = np.isin(key,library,kind='sort')
    return dict(paths=np.bincount(lane,minlength=valid.shape[1]),
                familiar=np.bincount(lane[known],minlength=valid.shape[1]))


def age_at_decision(deaths):
    """Number of preceding fast observations since the last reset."""
    steps = np.arange(len(deaths))[:,None]
    starts = np.pad(np.where(deaths[:-1],steps[:-1]+1,0),((1,0),(0,0)))
    return steps-np.maximum.accumulate(starts,axis=0)


def reversals(keys,valid):
    """Two-axis command A, B, A at 16 Hz. Count one excursion per middle sample."""
    valid = valid & (keys[:-1]!=3).all(-1) & (keys[1:]!=3).all(-1)
    switch = (keys[:-1]!=keys[1:]).any(-1)
    near = (np.arange(1,len(keys))%8<2)[:,None]
    triple = valid[:-1]&valid[1:]
    back = triple & switch[:-1] & (keys[:-2]==keys[2:]).all(-1)
    return dict(triples=triple.sum(0),reverted=back.sum(0),
                boundary=(near&valid).sum(0),boundary_changes=(near&valid&switch).sum(0),
                interior=(~near&valid).sum(0),interior_changes=(~near&valid&switch).sum(0))


def travel(pose,valid,steps=64):
    """Four-second paths, sampled every second, wholly within one life."""
    dx = np.diff(pose[...,:2],axis=0)
    step = np.linalg.norm(dx,axis=-1)
    bad = np.pad((~valid | (step>32)).cumsum(0),((1,0),(0,0)))
    cumulative = np.pad(step.cumsum(0,dtype='d'),((1,0),(0,0)))
    t,lane = np.where(bad[steps::16]==bad[:-steps:16])
    start = t*16
    dist = cumulative[start+steps,lane]-cumulative[start,lane]
    net = np.linalg.norm(pose[start+steps,lane,:2]-pose[start,lane,:2],axis=-1)
    moving = dist>=128
    straight = net[moving]/dist[moving]
    return dict(pieces=np.bincount(lane,minlength=valid.shape[1]),
                walked=np.bincount(lane,weights=dist,minlength=valid.shape[1]),
                traveling=np.bincount(lane[moving],minlength=valid.shape[1]),
                straight=np.bincount(lane[moving],weights=straight,minlength=valid.shape[1]),
                retrace=np.bincount(lane[moving],weights=straight<.25,minlength=valid.shape[1]))


def pro_travel(library):
    total = {}
    rows = json.loads(Path('/seven/index.json').read_text())
    for row in rows:
        if row['map']!='de_dust2' or row['split']!='test':
            continue
        with np.load(Path('/archive/scenes')/row['file'],allow_pickle=False) as data:
            p = data['players'].reshape(-1,10,9)
            ids = data['steamid']
            live = data['valid'].all(-1)&(p[...,7]>0)&(ids!=0)
            ok = live[:-1]&live[1:]&(ids[:-1]==ids[1:])&(p[:-1,:,6]==p[1:,:,6])
            ticks = data['tick']
            ok &= ((np.diff(data['round'])==0)&(np.diff(ticks)==4))[:,None]
        _,buttons,_,_ = native_labels(Path('/seven/native'),row['sha'],ticks,ids)
        k = buttons[...,0]
        u = np.stack(((k>>9)&3,(k>>3)&3),-1)
        for key,v in {**travel(p,ok),**paths(p,ok,library),**reversals(u,ok)}.items():
            total[key] = total.get(key,0.)+float(v.sum())
    return dict(windows=int(total['pieces']),moving=int(total['traveling']),
                reverts_per_s=16*total['reverted']/total['triples'],
                paths=int(total['paths']),supported=total['familiar']/total['paths'],
                speed=total['walked']/total['pieces']/4,efficiency=total['straight']/total['traveling'],
                retracing=total['retrace']/total['traveling'])


def matches(path,support,library):
    ticks = []
    windows = []
    seats = []
    stats = json.loads((path/'progress.json').read_text())
    if tuple(s['seed'] for s in stats)!=SEEDS:
        raise ValueError('unmatched deathmatch seeds')
    for seed in SEEDS:
        with np.load(path/f'{seed}.npz',allow_pickle=False) as raw:
            rec,events,end = raw['records'],raw['eliminations'],raw['outcome']
            if (rec.shape!=(960,WORLDS,6) or events.shape!=(960,WORLDS,24)
                    or not (end[:,4]==3840).all()):
                raise ValueError('incomplete match')
            boards = []
            ffa_counts(events,end,rec,1,boards=boards)
            seats.append((end[:,6].astype(int).tolist(),
                          hashlib.sha256(raw['positions'][0].tobytes()).hexdigest()))
            _,novel = progress(raw['positions'],rec,support)
            board = boards[0]
            x = style.trace(raw)
            windows.append(x)
            small = (x['net']>1)&(x['net']<=4)
            direct = small & (x['net']>.9*x['length'])
            def count(mask):
                return np.bincount(x['lane'][mask],minlength=WORLDS)
            def while_moving(values):
                mask = x['moving']
                return np.bincount(x['lane'][mask],weights=values[mask],minlength=WORLDS)
            live = (rec[:-1,:,4]==0)&(rec[:-1,:,5]==4)
            age = age_at_decision(rec[...,4]>0)
            ticks.append(dict(kills=rec[...,3].sum(0),deaths=rec[...,4].sum(0),
                 past4=(age>=64).mean(0),past30=(age>=480).mean(0),
                 moving=count(x['moving']),changes=while_moving(2*x['switch']),
                 lateral=while_moving(x['lateral']),
                 rank=board['rank'],first=board['first'],top3=board['top_three'],
                 novel=novel.sum(0),small=count(small),direct=count(direct),
                 **travel(raw['positions'],live),**paths(raw['positions'],live,library),
                 **reversals(raw['signals'][...,1:3],live),
                 big=count(x['net']>35),windows=count(np.ones_like(small,dtype=bool))))
    terms = {k:np.concatenate([r[k] for r in ticks]).astype(float) for k in ticks[0]}
    motion = style.combine(windows)
    result = dict(worlds=len(terms['kills']),kills=int(terms['kills'].sum()),deaths=int(terms['deaths'].sum()),
        style=style.similarity(motion,'test'),habits=habits.report(motion,'test'))
    for field in ('selection','route_usage','gate_kl','route_kl','conditional_tv','different_top'):
        if field in stats[0]:
            result[field] = float(np.mean([s[field] for s in stats]))
    if result.get('gate_kl',0)+result.get('route_kl',0)>1.e-6:
        result['gate_fraction'] = result['gate_kl']/(result['gate_kl']+result['route_kl'])
    return result,terms,seats


def aggregate(x):
    return dict(kd=x['kills']/np.maximum(x['deaths'],1.e-8),kills_per_min=x['kills'],
                past4=x['past4'],past30=x['past30'],
                changes=x['changes']/x['moving'],lateral=x['lateral']/x['moving'],
                reverts_per_s=16*x['reverted']/x['triples'],
                switch_near=x['boundary_changes']/x['boundary'],
                switch_between=x['interior_changes']/x['interior'],
                moving=x['moving']/x['windows'],
                paths=x['paths'],familiar=x['familiar'],supported=x['familiar']/np.maximum(x['paths'],1.e-8),
                speed=x['walked']/x['pieces']/4,efficiency=x['straight']/x['traveling'],
                retracing=x['retrace']/x['traveling'],
                rank=x['rank'],first=x['first'],top3=x['top3'],destinations=x['novel'],
                direct=x['direct']/np.maximum(x['small'],1.e-8),big=x['big']/x['windows'])


def deathmatch(root,comparison=None,controls_for=None):
    support = load_routes()
    with np.load(ROUTES,allow_pickle=False) as data:
        library = data['chains'][data['counts']>=3]
        sources = len(data['sources'])
    terms = {}
    summary = {}
    seats = None
    names = list(BASE)+[prefix+n for prefix in ('bc_','half_','') for n in TRIALS]+list(ABLATIONS)
    required = list(BASE)+['bc_'+n for n in TRIALS]+list(ABLATIONS)
    required += [prefix+n for prefix in ('half_','') for n in PPO_TRIALS]
    if comparison is not None:
        names = required = list(comparison)
    for name in names:
        folder = root if comparison is None else comparison[name]
        path = folder/f'matches_{name}'
        if not (path/'progress.json').exists():
            continue
        if not all((path/f'{seed}.npz').exists() for seed in SEEDS):
            continue
        r,x,actual = matches(path,support,library)
        if seats is not None and actual!=seats:
            raise ValueError('changed seat allocation')
        seats = actual
        metrics = aggregate({k:v.mean() for k,v in x.items()})
        for label,field in (('direct','direct_small_turns'),('big','turns_over_35'),
                            ('lateral','strafe_fraction'),('changes','changes_per_second'),('moving','moving')):
            if not np.isclose(metrics[label],r['style'][field],atol=1.e-6):
                raise ValueError(f'inconsistent {name} {label} counts')
        summary[name] = dict(**r,**{k:float(v) for k,v in metrics.items()})
        terms[name] = x
    # Resample matched lanes within each fixed gear block.
    rng = np.random.default_rng(6321)
    w = rng.multinomial(WORLDS,[1/WORLDS]*WORLDS,size=(10000,len(SEEDS)))
    w = w.reshape(10000,-1)/(WORLDS*len(SEEDS))
    draws = {a:aggregate({k:w@z for k,z in x.items()}) for a,x in terms.items()}
    paired = {}
    for a in draws:
        trial = ABLATIONS[a][1] if a in ABLATIONS else a.removeprefix('half_')
        controls = list(BASE)+['bc_'+trial,'half_'+a,trial]
        if trial.endswith('2'):
            controls.append(a[:-1]+'1')
        if controls_for is not None:
            controls = controls_for(a)
        for b in dict.fromkeys(controls):
            if a!=b and b in draws:
                paired[a+' - '+b] = {k:[summary[a][k]-summary[b][k],
                          *np.quantile(draws[a][k]-draws[b][k],[.025,.975]).tolist()] for k in draws[a]}
    with np.load(style.ASSET.with_name(style.ASSET.stem+'_test.npz')) as data:
        human = json.loads(str(data['summary']))
    human['travel'] = pro_travel(library)
    human['library'] = dict(demos=sources,paths=len(library))
    history = {}
    for name in TRIALS:
        source = root/f'train_{name}'/'progress.json'
        if source.exists():
            history[name] = json.loads(source.read_text())
    return dict(worlds_per_model=WORLDS*len(SEEDS),seeds=SEEDS,models=summary,
                missing=sorted(set(required)-summary.keys()),
                paired=paired,human=human,training=history)


def report(root,args):
    torch.set_num_threads(4)
    if args.arm=='dm':
        out = deathmatch(root)
        if out['missing']:
            print('Partial report. Missing',*out['missing'])
        for k,r in out['models'].items():
            print(k,*[round(r[f],3) for f in ('kd','kills_per_min','rank','destinations','direct','big')])
        name = 'dm'
    else:
        name = args.split
        out = navigation(root,name)
        out['distribution'] = distribution(root,name)
        out['inventory'] = inventory(root)
        out['training'] = {}
        for f in FAMILIES:
            ck = load(root/f'{f}.pt')
            out['training'][f] = {k:v for k,v in ck.items() if k!='state'}
        for k,v in out['cases'].items():
            print(k,*[round(v[f],3) for f in ('ade','whole','angle_rate','yaw')])
    (root/f'{name}-report.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
