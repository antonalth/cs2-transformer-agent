"""Paired deathmatch report and one-second outcomes after a new sighting."""
import argparse
import json
from pathlib import Path
import numpy as np

from .route_report import deathmatch, SEEDS, WORLDS


def contacts(records,used=None):
    """Count the next 16 decisions, inclusive, stopping at respawn or match end."""
    seen,dealt,hurt,k,d,ticks = np.moveaxis(records,-1,0)
    valid = ticks>0
    age = np.full(records.shape[1],16)
    onset = np.zeros_like(valid)
    for t in range(len(records)):
        now = (seen[t]>0)&valid[t]
        onset[t] = now & (age>=16)
        age = np.where(now,0,age+1)
        age[d[t]>0] = 16
    # Avoid censoring the outcome after a late sighting.
    t,lane = np.nonzero(onset[:len(onset)-15])
    ix = t[:,None]+np.arange(16)
    live = np.cumsum(d,0)-d
    within = ((live[ix,lane[:,None]]==live[t,lane,None]) & valid[ix,lane[:,None]])
    def hits(key):
        return within & (key[ix,lane[:,None]]>0)
    def first(key):
        return np.where(hits(key),np.arange(16),16).min(-1)
    out,inc = first(dealt),first(hurt)
    mask = np.ones_like(t,dtype=bool)
    def counts(m):
        def count(good):
            return np.bincount(lane[m & good],minlength=records.shape[1])
        return dict(n=count(mask),damage=count(out<16),incoming=count(inc<16),
                    first_damage=count(out<inc),kill=count(first(k)<16),death=count(first(d)<16))
    total = counts(mask)
    total['sightings'] = onset.sum(0)
    if used is not None:
        previous = np.maximum(0,t-1)
        keep = (t>0)&(d[previous,lane]==0)&valid[previous,lane]
        route = used[previous,lane]
        for name,group in [('after_route',route),('after_base',~route)]:
            total.update({name+'_'+key:v for key,v in counts(keep&group).items()})
        switched = np.zeros_like(used,dtype=bool)
        switched[1:] = (used[1:]!=used[:-1])&(d[:-1]==0)&valid[:-1]&valid[1:]
        total['switches'] = switched.sum(0)
        total['immediate_return'] = (switched[1:]&switched[:-1]).sum(0)
        transitions = hits(switched).sum(1)
        total['contact_switches'] = np.bincount(lane,weights=transitions,minlength=records.shape[1])
        total['multiple'] = np.bincount(lane[transitions>=2],minlength=records.shape[1])
    return total


def ratios(x):
    fields = ['damage','incoming','first_damage','kill','death']
    return dict(sightings=x['sightings'],eligible=x['n'],
                **{k:x[k]/np.maximum(1e-8,x['n']) for k in fields})


def assignments(raw, options, used):
    """Intent to treat. At step 0 the 65/35 gate is randomized before the next action."""
    r = raw['records']
    if options.shape!=(len(r)//16,r.shape[1]):
        raise ValueError('missing or duplicated gate decisions')
    windows = r.reshape(len(options),16,r.shape[1],6)
    # The first snapshot precedes the actions. Keep the whole ensuing second
    # including a death, even if the sampled route never gets to move.
    seen = windows[:,0,:,0]>0
    route = options!=8
    outcome = windows.sum(1)
    results = {}
    for tag,group in [('all',np.ones_like(seen)),('seen',seen),('quiet',~seen)]:
        for branch,selected in [('route',route),('defer',~route)]:
            active = group & selected
            rows = dict(n=active, kills=outcome[...,3]*active, deaths=outcome[...,4]*active,
                        damage=outcome[...,1]*active, hits=(outcome[...,1]>0)&active,
                        ownership=used.reshape(len(options),16,-1).mean(1)*active,
                        visible=(outcome[...,0]>0)&active)
            results[tag+'_'+branch] = {k:x.sum(0) for k,x in rows.items()}
    return results


def contrast(blocks,w):
    out = {}
    for group in ('all','seen','quiet'):
        totals = {}
        for branch in ('route','defer'):
            data = [block[group+'_'+branch] for block in blocks]
            counts = {k:np.concatenate([x[k] for x in data]) for k in data[0]}
            totals[branch] = {k:np.r_[v.sum(),w@v] for k,v in counts.items()}
        comparison = {}
        for field in totals['route']:
            if field=='n':
                continue
            a,b = (x[field]/np.maximum(x['n'],1e-8) for x in totals.values())
            comparison[field] = dict(route=float(a[0]),defer=float(b[0]),diff=float(a[0]-b[0]),
                                     interval=np.quantile((a-b)[1:],[.025,.975]).tolist())
        out[group] = dict(n={k:int(v['n'][0]) for k,v in totals.items()},metrics=comparison)
    return out


def training(root):
    """Check that the saved planner, executor and D all actually changed."""
    if not (root/'progress.json').exists():
        return {}
    import torch
    from .slow_report import load
    from .rl_coord import BASE, SOURCE, checkpoint_path, digest
    paths = [checkpoint_path(BASE['D']),SOURCE/'long.pt',SOURCE/'carry.pt']
    hashes = {str(p):digest(p) for p in paths}
    temporal = load(paths[0])['dm']['temporal_head']['weights']
    slow = load(paths[1])['state']
    fast = load(paths[2])['state']
    parents = {**{'temporal.'+k:v for k,v in temporal.items()},
               **{'route.'+k:v for k,v in slow.items() if k.startswith(('rank.','context.','quality.','delta.'))},
               'keys.weight':fast['chunk.net.2.weight'].view(4,15,512)[:,2:8].reshape(24,512),
               'keys.bias':fast['chunk.net.2.bias'].view(4,15)[:,2:8].reshape(24)}
    parents['temporal.inputs.0.weight'] = torch.nn.functional.pad(parents['temporal.inputs.0.weight'],(0,10))
    history = json.loads((root/'progress.json').read_text())
    out = []
    for row in history:
        ck = load(root/f"{row['step']}.pt")
        if ck['sources'] != hashes or ck['history'][-1] != row:
            raise ValueError('checkpoint provenance mismatch')
        net = ck['net']
        deltas = {}
        for prefix in ('route.rank','route.quality','keys','temporal.gru','temporal.actor','route.delta','temporal.scope'):
            diff = [net[k]-v for k,v in parents.items() if k.startswith(prefix+'.')]
            if diff:
                deltas[prefix] = torch.cat([x.flatten() for x in diff]).norm().item()
        deltas['handoff'] = net['temporal.inputs.0.weight'][:,-10:].norm().item()
        deltas['defer'] = net['route.defer.weight'].norm().item()
        if any((v!=0) == (k in ('route.delta','temporal.scope')) for k,v in deltas.items()):
            raise ValueError(f'wrong set of updated parameters {deltas}')
        group = row['rank']
        if len({v['updates'] for v in group})!=1 or {v['seed'] for v in group}.intersection(SEEDS):
            raise ValueError('update count mismatch or overlapping seeds')
        out.append(dict(step=row['step'],decisions=row['decisions'],seconds=row['seconds'],
                        updates=group[0]['updates'],replay_error=max(group[0]['replay_error']),
                        kl=group[0]['kl'],weight_change_l2=deltas))
    return dict(sources=hashes,steps=out)


def score(root,initial=None):
    paths = dict(D=root.parent/'routes01', B=root.parent/'routes01', rank=root.parent/'roam63a')
    if initial is not None:
        paths['step0'] = root.parent/initial
    for folder in sorted(root.glob('matches_step*')):
        if (folder/'progress.json').exists():
            paths[folder.name.removeprefix('matches_')] = root
    report = deathmatch(root,paths,lambda a:('rank','D','B','step0_move',a.split('_')[0]))
    if report['missing']:
        raise RuntimeError(report['missing'])
    if 'step0' in paths:
        for seed in SEEDS:
            with np.load(paths['step0']/'matches_step0'/f'{seed}.npz') as raw, \
                    np.load(paths['rank']/'matches_rank'/f'{seed}.npz') as ref:
                for field in ref.files:
                    np.testing.assert_array_equal(raw[field],ref[field])
    rng = np.random.default_rng(6250)
    w = rng.multinomial(WORLDS,[1/WORLDS]*WORLDS,size=(10000,len(SEEDS)))
    w = w.reshape(10000,-1)/(WORLDS*len(SEEDS))
    draws = {}
    detail = {}
    choices = {}
    for case,base in paths.items():
        path = base/('matches_'+case)
        records = []
        gates = []
        for seed in SEEDS:
            with np.load(path/f'{seed}.npz') as raw:
                usage = path/f'{seed}-handoff.npz'
                used = None
                if usage.exists():
                    with np.load(usage) as z:
                        used = z['used']
                        gates.append(assignments(raw,z['options'],used))
                terms = contacts(raw['records'],used)
                if terms['sightings'].sum()!=json.loads((path/f'{seed}.json').read_text())['sightings']:
                    raise ValueError('sighting mismatch')
                records.append(terms)
        x = {k:np.concatenate([r[k] for r in records]).astype(float) for k in records[0]}
        if gates:
            choices[case] = contrast(gates,w)
        means = ratios({k:v.mean() for k,v in x.items()})
        draws[case] = ratios({k:w@v for k,v in x.items()})
        detail[case] = {k:float(v) for k,v in means.items()}
        for name in ('after_route','after_base'):
            if name+'_n' in x:
                counts = {k.removeprefix(name+'_'):int(v.sum()) for k,v in x.items() if k.startswith(name+'_')}
                detail[case][name] = counts
        if 'switches' in x:
            detail[case].update(switches_per_min=float(x['switches'].mean()),
                                returns_per_min=float(x['immediate_return'].mean()),
                                switches_per_contact=float(x['contact_switches'].sum()/x['n'].sum()),
                                multiple_fraction=float(x['multiple'].sum()/x['n'].sum()))
        m = report['models'][case]
        print(case,'KD, K/min, cells, reversals, sightings/min, P(damage, first, K, D)',
              *[round(v,4) for v in (m['kd'],m['kills_per_min'],m['destinations'],m['reverts_per_s'],
                    means['sightings'],means['damage'],means['first_damage'],means['kill'],means['death'])])
    pairs = {}
    for a in draws:
        for b in ('D','B','rank','step0_move',a.split('_')[0]):
            if a==b or b not in draws:
                continue
            pairs[a+' - '+b] = {k:[detail[a][k]-detail[b][k],
                                   *np.quantile(draws[a][k]-draws[b][k],[.025,.975]).tolist()] for k in draws[a]}
    report.update(contact=detail,contact_pairs=pairs,choices=choices,ppo=training(root))
    (root/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--initial')
    args = p.parse_args()
    if not args.name.isidentifier() or (args.initial and not args.initial.isidentifier()):
        p.error('invalid run name')
    score(Path('/out')/args.name,args.initial)
