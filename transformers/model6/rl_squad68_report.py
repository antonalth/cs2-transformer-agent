"""Paired world statistics, plus replaying multiple actors on identical histories."""
import argparse
import json
import numpy as np
import torch

from .rl_squad65_report import aggregate,match,result,summarize,compare
from .rl_squad68 import ROOT,reference
from .slow_report import load


@torch.no_grad()
def matched(root,names):
    """Intervene on identical held-out histories. Reuse plans for changes to local inputs."""
    data = {}
    x,_,a,mask,alive = load(ROOT/'samples'/'dev000.pt')
    data['dev'] = (x,alive,torch.zeros_like(alive),mask,a[...,:2].sum(-2))
    for spec in ('joint','final'):
        path = root/f'{spec}_dm_679000.pt'
        item = load(path)
        with np.load(path.with_suffix('.npz')) as z:
            cmd = torch.from_numpy(z['angles'][...,1,:])
        data[spec] = item['x'],item['live'],item['fresh'],item['live'],cmd
    result = {}
    for name in names:
        net = reference(name).eval()
        result[name] = {}
        for origin,items in data.items():
            totals = []
            for x,live,fresh,valid,cmd in zip(*(v.split(8) for v in items)):
                pair = torch.nn.functional.pad(valid[:,:,1:] & valid[:,:,:-1] & ~fresh[:,:,1:],(1,0))
                slow = (cmd.norm(dim=-1).roll(1,2)<.25) & pair
                p = net(x,live,fresh)[0]
                q = net(x,live,fresh,shuffle=True)[0]
                muted = x.clone()
                muted[...,512:515] = 0
                r = net(muted,live,fresh)[0]
                def travel(out):
                    return out[...,:2].sum(-2).norm(dim=-1)*16
                def movement(out):
                    return out[...,0,2:8].unflatten(-1,(2,3)).argmax(-1)
                totals.append(torch.stack([valid.sum(),travel(p)[valid].sum(),travel(p-r)[valid].sum(),
                                         travel(p-q)[valid].sum(),((movement(p)!=movement(q)).any(-1)&valid).sum(),
                                         slow.sum(),pair.sum(),travel(p)[slow].sum(),travel(p)[pair & ~slow].sum()]))
            n,raw,local,plan,changed,s,t,ss,fast = torch.stack(totals).double().sum(0).tolist()
            row = dict(n=int(n),speed=raw/n,local_delta=local/n,wrong_plan_delta=plan/n,
                       key_change=100*changed/n,quiet_pct=100*s/t,quiet=ss/s,active=fast/(t-s))
            result[name][origin] = row
            print(name,origin,{k:round(v,3) for k,v in row.items()},flush=True)
    (root/'matched.json').write_text(json.dumps(result,indent=2,allow_nan=False))


@torch.no_grad()
def teammates(root,names):
    """Keep the focal player's frames and HUD. Swap the other four streams together."""
    x,_,a,mask,alive = load(ROOT/'samples'/'dev000.pt')
    donor = torch.arange(len(x)).roll(len(x)//2)
    stats = {}
    for name in names:
        net = reference(name).eval()
        totals = []
        for ids in torch.arange(len(x)).split(8):
            def axes(p):
                return p[...,0,2:8].unflatten(-1,(2,3)).argmax(-1)
            p = net(x[ids],alive[ids])[0]
            alt = []
            for seat in range(5):
                # Keep the four donor histories synchronized, including their live masks.
                feats,live = x[donor[ids]],alive[donor[ids]]
                feats[:,seat],live[:,seat] = x[ids,seat],alive[ids,seat]
                alt.append(net(feats,live)[0][:,seat])
            q = torch.stack(alt,1)
            y = a[ids,...,0,2:4].long()
            valid = mask[ids] & (y<3).all(-1)
            pred,other = axes(p)[valid],axes(q)[valid]
            turns = (p-q)[...,:2].sum(-2).norm(dim=-1)
            totals.append(torch.stack([valid.sum(),(pred==y[valid]).all(-1).sum(),
                                       (other==y[valid]).all(-1).sum(),(other!=pred).any(-1).sum(),
                                       turns[valid].double().sum()]))
        n,right,wrong,changed,turn = torch.stack(totals).sum(0).tolist()
        stats[name] = dict(n=int(n),normal=right/n,replaced=wrong/n,
                           changed_pct=100*changed/n,delta_deg_s=16*turn/n)
        print(name,stats[name],flush=True)
    (root/'teammates.json').write_text(json.dumps(stats,indent=2,allow_nan=False))


@torch.no_grad()
def response(path):
    item = load(path)
    x,live,fresh = [item[k] for k in ('x','live','fresh')]
    # Identical feature streams. Remove one contribution at a time.
    rows = {}
    for key in ('joint','early','middle','bc','final'):
        net = reference(key).eval()
        def raw(x):
            return net(x,live,fresh)[0][...,:2].sum(-2)
        def speed(v):
            return round(16*v[live].norm(dim=-1).mean().item(),3)
        p = raw(x)
        row = dict(base=speed(p),spawn=round(16*p[live & fresh].norm(dim=-1).mean().item(),3))
        if path.stem.split('_')[0]==key and 'free' not in path.stem:
            with np.load(path.with_suffix('.npz')) as z:
                rec = torch.from_numpy(z['angles'][...,0,:])
                row['max_replay_error'] = (rec-p).abs().max().item()
        if key in ('joint','bc','final'):
            blank = x.clone()
            blank[...,512:515] = 0
            muted = raw(blank)
            row.update(no_local_xy_depth=speed(muted),local_change=speed(muted-p))
            if 'flow' in item:
                blank = x.clone()
                blank[...,:512] -= item['flow']
                muted = raw(blank)
                row.update(no_flow=speed(muted),flow_change=speed(muted-p))
            act = net.act
            net.act = lambda f,z,age: act(f,torch.zeros_like(z),torch.zeros_like(age))
            muted = raw(x)
            row.update(no_plan=speed(muted),plan_change=speed(muted-p))
        rows[key] = row
    print(path.stem,rows,flush=True)
    return rows


def summary(paths,starts):
    rows = []
    sizes = []
    contact = []
    for path in paths:
        with np.load(path,allow_pickle=False) as data:
            info = json.loads(str(data['info']))
            trace,a,init = data['trace'],data['angles'],data['start']
        key = (info['kind'],info['seed'])
        np.testing.assert_array_equal(starts.setdefault(key,init),init)
        if not (trace[...,13].sum(2)==1).all() or not np.isfinite(a).all():
            raise ValueError(path)
        live = trace[...,12]>0
        pair = live[:,:,:-1] & live[:,:,1:] & (trace[:,:,1:,17]==0)
        sizes.append(np.linalg.norm(a[:,:,:-1][pair],axis=-1))
        contact.append(trace[:,:,:-1,7][pair]>0)
        rows.extend(match(world,info['kind']) for world in trace)
    movement,games = zip(*rows)
    total = aggregate(movement)
    m = summarize(total,total)
    for k in ('camera_tv','distance_tv','key_tv','distributions'):
        m.pop(k)
    rates = 16*np.concatenate(sizes).astype(np.float64)
    m['raw'],m['decoded'] = rates.mean(0).tolist()
    visible = np.concatenate(contact)
    for label,mask in [('visible',visible),('other',~visible)]:
        # Visibility is only an evaluation slice. Different policies visit different states.
        m[label] = dict(pairs=int(mask.sum()),decoded=float(rates[mask,1].mean()) if mask.any() else None)
    stats = ('pairs','camera','stopped','coverage','paths','reverts','triples','efficiency','moving')
    return dict(score=result(games),motion=m,games=games,
                totals={k:[float(s[k]) for s in movement] for k in stats})


def intervals(row):
    """Cluster resampling. Use the same whole worlds for every endpoint."""
    n = len(row['games'])
    idx = np.random.default_rng(6505).integers(n,size=(10000,n))
    a = {k:np.asarray(v)[idx].sum(-1) for k,v in row['totals'].items()}
    return dict(camera_deg_s=16*a['camera']/np.maximum(a['pairs'],1),
                stopped_pct=100*a['stopped']/np.maximum(a['pairs'],1),
                cells_4s=a['coverage']/np.maximum(a['paths'],1),
                reversals_s=16*a['reverts']/np.maximum(a['triples'],1),
                path_efficiency=a['efficiency']/np.maximum(a['moving'],1))


def collect():
    """Audit the shared initial states across runs and export a portable report."""
    from .squad68 import ARMS
    data = dict(screen={},training={},simulator_seed=680100,repeated={})
    starts = {}
    for folder in ('baseline','causes','study','skill','topology','confirm','controls'):
        report = json.loads((ROOT/folder/'report.json').read_text())
        for mode,slate in report.items():
            for name,r in slate.items():
                for seed in r['starts']:
                    if seed==data['simulator_seed']:
                        raise RuntimeError('training replay included in evaluation')
                    path = ROOT/folder/f'{name}_{mode}_{seed}.npz'
                    with np.load(path,allow_pickle=False) as z:
                        init = z['start']
                    np.testing.assert_array_equal(starts.setdefault((mode,seed),init),init)
                item = dict(starts=r['starts'],score=r['score'],motion=r['motion'])
                if folder in ('confirm','controls'):
                    item['paired_95'] = r['paired']
                    data.setdefault(folder,{}).setdefault(mode,{})[name] = item
                else:
                    data['screen'].setdefault(mode,{})[name] = item
    for name in ARMS:
        state = load(ROOT/(name+'.pt'))
        if name not in data['screen']['dm'] or state['name']!=name:
            raise RuntimeError(f'missing screen or wrong checkpoint for {name}')
        data['training'][name] = {k:v for k,v in state.items() if k!='net'}
    for mode,expected in [('dm',48),('late',24),('full',24)]:
        rows = data['confirm'][mode]
        if rows.keys()!=data['confirm']['dm'].keys() or any(
                row['score']['worlds']!=expected or row['starts']!=rows['joint']['starts']
                for row in rows.values()):
            raise RuntimeError(f'unbalanced confirmation set for {mode}')
    for name in data['controls']['dm'].keys() & data['confirm']['dm'].keys():
        file = f'{name}_dm_681200.npz'
        with np.load(ROOT/'controls'/file) as a, np.load(ROOT/'confirm'/file) as b:
            data['repeated'][name] = dict(trace=np.array_equal(a['trace'],b['trace']),
                                          angles=np.array_equal(a['angles'],b['angles']))
    data['matched'] = json.loads((ROOT/'baseline'/'matched.json').read_text())
    _,_,action,valid,_ = load(ROOT/'samples'/'dev000.pt')
    speed = action[...,:2].sum(-2).norm(dim=-1)*16
    pair = valid[:,:,1:] & valid[:,:,:-1]
    quiet = speed[:,:,:-1]<4
    data['dev_camera'] = dict(n=int(valid.sum()),speed=float(speed[valid].mean()),
                              quiet=float(speed[:,:,1:][pair & quiet].mean()),
                              active=float(speed[:,:,1:][pair & ~quiet].mean()))
    data['teammates'] = json.loads((ROOT/'baseline'/'teammates.json').read_text())
    data['empty'] = json.loads((ROOT/'empty'/'navigation.json').read_text())
    data['replay'] = json.loads((ROOT/'replay'/'probe.json').read_text())
    print('audited',len(starts),'start batches and',len(data['training']),'checkpoints')
    (ROOT/'results.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    parser.add_argument('--probe',action='store_true')
    parser.add_argument('--empty',action='store_true')
    parser.add_argument('--matched',nargs='+')
    parser.add_argument('--teammates',nargs='+')
    args = parser.parse_args()
    if not args.run.isidentifier():
        raise ValueError('bad run')
    root = ROOT/args.run
    if args.teammates:
        teammates(root,args.teammates)
        return
    if args.run=='collect':
        collect()
        return
    if args.matched:
        matched(root,args.matched)
        return
    if args.empty:
        from .squad68_empty import report
        report(root)
        return
    if args.probe:
        samples = {p.stem:response(p) for p in sorted(root.glob('*_dm_*.pt'))}
        (root/'probe.json').write_text(json.dumps(samples,indent=2,allow_nan=False))
        return
    starts = {}
    report = {}
    for mode in ('dm','late','full'):
        slate = report[mode] = {}
        for spec in sorted({p.stem.rsplit('_',2)[0] for p in root.glob(f'*_{mode}_*.npz')}):
            paths = sorted(root.glob(f'{spec}_{mode}_[0-9]*.npz'))
            row = slate[spec] = summary(paths,starts)
            row['starts'] = [int(p.stem.split('_')[-1]) for p in paths]
            s,m = row['score'],row['motion']
            print(f"{mode:4} {spec:22} {s['kills']:3}/{s['deaths']:3} kd {s['kd']:.3f} "
                  f"wins {s['wins']:2}/{s['worlds']} clock {s['clock_wins']} saw {s['seats_with_sighting']:3} "
                  f"raw {m['raw']:5.1f} cam {m['camera_deg_s']:5.1f} snaps {m['snaps_min']:5.1f} "
                  f"rev {m['reversals_s']:.2f} cells {m['cells_4s']:.2f} stop {m['stopped_pct']:4.1f} "
                  f"eff {m['path_efficiency']:.2f}",flush=True)
        bounds = {k:intervals(r) for k,r in slate.items()}
        for k,r in slate.items():
            r['paired'] = {j:compare(r['games'],q['games']) for j,q in slate.items()
                           if k!=j and q['starts']==r['starts'] and len(q['games'])==len(r['games'])}
            for other,values in r['paired'].items():
                values.update({metric:np.percentile(series-bounds[other][metric],[2.5,97.5]).tolist()
                               for metric,series in bounds[k].items()})
    (root/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
