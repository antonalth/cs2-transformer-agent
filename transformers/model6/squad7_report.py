"""Paired games and a randomized test of movement toward a reassigned intention."""
import json
from pathlib import Path

import numpy as np
import torch

from .executor import relative
from .rl_squad65_report import match,aggregate,human,result,summarize,compare


def interval(x):
    """Bootstrap whole worlds. No frame or seat is an independent replicate."""
    x = np.asarray(x,dtype=float)
    rng = np.random.default_rng(7051)
    draws = rng.integers(len(x),size=(10000,len(x)))
    lo,hi = np.quantile(x[draws].mean(1),[.025,.975])
    return dict(mean=float(x.mean()),ci95=[float(lo),float(hi)])


def boundary(trace):
    """Compare the first plan-controlled action versus the next seven within a life."""
    z = torch.as_tensor(trace)
    start = torch.arange(0,z.size(2)-9,8)
    life = z[...,17].long().cumsum(2)
    use = life[:,:,start]==life[:,:,start+9]
    key = (z[...,5:7].diff(dim=2)!=0).any(-1).float()
    camera = (z[...,3:5].diff(dim=2)+180)%360-180
    change = camera.diff(dim=2).norm(dim=-1)
    values = {}
    for kind,sequence in [('turn_change',change),('key_flip',key)]:
        # Switch from control at t to t+1, turn from t+1 to t+2.
        by_age = sequence[:,:,start[:,None]+torch.arange(8)]
        delta = by_age[...,0]-by_age[...,1:].mean(-1)
        values[kind] = interval(((use*delta).sum((1,2))/use.sum((1,2)).clamp_min(1)).numpy())
    return values


def follow(trace,forecast,peer,swap):
    """Score each forecast as issued. Heading and errors are in its original ego frame."""
    tr,plan,other,swap = [torch.as_tensor(x) for x in (trace,forecast,peer,swap)]
    w,s,t = tr.shape[:3]
    assert tr[...,12].gt(0).all() and tr[:,:,0,17].bool().all()
    life = tr[...,17].long().cumsum(2)
    start = torch.arange(0,t,8)
    now = tr[:,:,start]
    donor = plan.gather(1,other[...,None,None].expand_as(plan))
    scores = {}
    for j,k in enumerate((8,16,24,32)):
        end = (start+k).clamp_max(t-1)
        valid = (start+k<t)&(life[:,:,end]==life[:,:,start])
        target = relative(now,tr[:,:,end])
        actual = target[...,:2]
        pred = plan[...,j,:2]
        wrong = donor[...,j,:2]
        dist = actual.norm(dim=-1)
        err = (pred-actual).norm(dim=-1)
        peer_err = (wrong-actual).norm(dim=-1)
        previous = (start-4).clamp_min(0)
        history = (start>=4)&(life[:,:,previous]==life[:,:,start])
        velocity = -relative(now,tr[:,:,previous])[...,:2]*k/4
        moving = valid & (dist>=64)
        hit = (pred*actual).sum(-1)>pred.norm(dim=-1)*dist*(.5**.5)
        front = actual[...,0]>dist*(.5**.5)
        yaw = target[...,3].deg2rad()
        pitch = -tr[:,:,end,4].deg2rad()
        view = torch.stack((pitch.cos()*yaw.cos(),pitch.cos()*yaw.sin(),pitch.sin()),-1)
        angle = ((plan[...,j,3:]*view).sum(-1).clamp(-1,1)).acos().rad2deg()
        def avg(y,mask=valid):
            return float(y[mask].double().mean()) if mask.any() else None
        scores[str(k/16)] = dict(n=int(valid.sum()),error=avg(err),peer=avg(peer_err),
            distance=avg(dist),predicted=avg(pred.norm(dim=-1)),view_deg=avg(angle),
            gain_over_velocity=avg((velocity-actual).norm(dim=-1)-err,valid&history),
            moving=int(moving.sum()),heading45=avg(hit,moving),forward45=avg(front,moving),
            off_axis=avg(hit,moving&~front),off_axis_n=int((moving&~front).sum()))
    # Live randomized encouragement: compare projection toward the OTHER plan when
    # swapped vs retained. Use every issue, including deaths. Freeze displacement
    # at the last pre-respawn pose to avoid post-treatment survivor conditioning.
    diff = donor[...,0,:2]-plan[...,0,:2]
    sep = diff.norm(dim=-1)
    direction = diff/sep[...,None].clamp_min(1e-6)
    # First action is at issue+1. Last outcome at issue+9.
    steps = start[:,None]+torch.arange(1,10)
    same = life[:,:,steps.clamp_max(t-1)]==life[:,:,start,None]
    final = (start+same.sum(-1)).clamp_max(t-1)
    last = tr.gather(2,final[...,None].expand_as(now))
    xy = relative(now,last)[...,:2]
    prior = (start-4).clamp_min(0)
    coast = -relative(now,tr[:,:,prior])[...,:2]*(9/4)
    can_coast = (start>=4)&(life[:,:,prior]==life[:,:,start])
    xy = xy-coast*can_coast[...,None]
    progress = (xy*direction).sum(-1)
    def contrast(mask):
        # Within-game treated and untreated means, followed by a game bootstrap.
        values = []
        for i in range(w):
            a = progress[i][mask[i]&swap[i]]
            b = progress[i][mask[i]&~swap[i]]
            if len(a) and len(b):
                values.append(float(a.mean()-b.mean()))
        return dict(n=int(mask.sum()),games=len(values),**(interval(values) if values else {}))
    eligible = (start+9<t)&(sep>1e-3)
    scores['assignment'] = dict(all=contrast(eligible),divergent=contrast(eligible&(sep>=48)),
                                 fraction_swapped=float(swap.float().mean()))
    return scores


def report(root,args):
    if args.suite=='pooled_static':
        return pooled_static(root,args.until)
    folder = root/('confirm' if args.suite=='confirm' else 'matches')
    step = args.until
    grouped,starts,all_games,by_world = {},{},{},{}
    for path in sorted(folder.glob(f'{step}_*.npz')):
        with np.load(path,allow_pickle=False) as data:
            info = json.loads(str(data['info']))
            name,mode,kind = (info[k] for k in ('arm','mode','kind'))
            key = kind,info['seed']
            np.testing.assert_array_equal(starts.setdefault(key,data['start']),data['start'])
            assert info['step']==step
            grouped.setdefault((name,mode,kind),[]).append((info['seed'],path))
    if not grouped:
        raise ValueError('no games')
    ref = human(Path('/out/squad65data'))
    summary = dict(step=step,human=summarize(ref,ref),arms={},deltas={})
    def arm(name):
        return summary['arms'].setdefault(name,{})
    for (name,mode,kind),games in grouped.items():
        stats,traces,forks,seconds = [],[],[],0
        for seed,path in sorted(games):
            with np.load(path,allow_pickle=False) as data:
                trace = data['trace']
                assert np.isfinite(trace).all() and (trace[...,13].sum(2)==1).all()
                stats.extend(match(z,kind) for z in trace)
                seconds += json.loads(str(data['info']))['seconds']
                if kind=='dm' and (mode in ('normal','cool') or mode.startswith('random')):
                    traces.append([data[k] for k in ('trace','forecast','peer','swap')])
                    if 'fork_t' in data:
                        forks.append({k[5:]:data[k] for k in data.files if k.startswith('fork_')})
        motion,game = zip(*stats)
        m = summarize(aggregate(motion),ref)
        row = dict(performance=result(game),motion=m,blocks=sorted(k for k,_ in games),
                   wall_seconds=seconds,decisions_per_s=16*sum(i['seconds'] for i in game)/seconds)
        if traces:
            parts = [np.concatenate(arr) for arr in zip(*traces)]
            if mode.startswith('random') and (parts[-1].all() or not parts[-1].any()):
                raise ValueError('reassignment did not run')
            row['follow'] = follow(*parts)
            row['boundary'] = boundary(parts[0])
            if forks:
                from .squad7_fork import measures
                assert len(forks)==len(traces)
                data = {k:np.concatenate([x[k] for x in forks]) for k in forks[0]}
                row['fork'] = measures(parts[0],parts[1],data,interval)
                print(name,mode,'replay mismatches',row['fork']['sham_fail'],'of',row['fork']['sham_n'],
                      'toward donor',row['fork']['all']['toward'])
        arm(name).setdefault(mode,{})[kind] = row
        all_games[name,mode,kind] = game
        by_world[name,mode,kind] = [summarize(x,ref) for x in motion]
        perf = row['performance']
        print(name,mode,kind,'n',len(stats),'kills',perf['kills'],'deaths',perf['deaths'],
              'wins',perf['wins'],'kd',round(perf['kd'],3),'camera',round(m['camera_deg_s'],1),
              'cells',round(m['cells_4s'],2),'efficiency',round(m['path_efficiency'],3))
    for name in summary['arms']:
        dev = folder/f'{step}_{name}_dev.json'
        if dev.is_file():
            arm(name)['dev'] = json.loads(dev.read_text())
    for key,first in all_games.items():
        name,mode,kind = key
        refs = [('base','normal'),('G','normal'),('A','normal'),('B','normal'),('C','normal')]
        # Compare compact interfaces with and without simulator supervision in
        # the same worlds. Also compare token counts within each label source.
        if name.endswith('_sim'):
            refs.append((name.replace('_sim','_lite'),'normal'))
            refs.extend([('B_static','normal'),('B_static_sim','normal')])
        if name=='B_limit_sim':
            refs.append(('B_goal_sim','normal'))
        if name in ('B_lite','B_sim'):
            refs.append(('A'+name[1:],'normal'))
        if mode!='normal':
            refs = [(name,'normal')]
        for old,oldmode in refs:
            other = old,oldmode,kind
            if key==other or other not in all_games:
                continue
            if arm(name)[mode][kind]['blocks']!=arm(old)[oldmode][kind]['blocks']:
                continue
            delta = compare(first,all_games[other])
            for k in ('cells_4s','path_efficiency','snaps_min','reversals_s','camera_step_change','stopped_pct'):
                delta[k] = interval([u[k]-v[k] for u,v in zip(by_world[key],by_world[other])])
            cid = f'{name}.{mode}-{old}.{oldmode}.{kind}'
            summary['deltas'][cid] = delta
    path = root/f'confirm{step}.json' if args.suite=='confirm' else root/f'results{step}.json'
    path.with_suffix('.partial').write_text(json.dumps(summary,indent=2,allow_nan=False))
    path.with_suffix('.partial').replace(path)


def pooled_static(root,step):
    """Pool only policies evaluated on every primary and confirmation start."""
    from .rl_squad7 import STATIC_SIM
    labels = [(name,'normal') for name in ('B_static',*STATIC_SIM)]
    labels += [(name,'no_plan') for name in ('B_static','B_static_sim','B_limit_sim')]
    labels += [('B_limit_sim','no_goal')]
    rows,starts = {},{}
    ref = human(Path('/out/squad65data'))
    summary = dict(arms={},deltas={})
    for name,mode in labels:
        games = []
        for b in (*range(4),*range(40,48)):
            folder = root/('matches' if b<4 else 'confirm')
            path = folder/f'{step}_{name}_{mode}_dm_{b}.npz'
            with np.load(path,allow_pickle=False) as data:
                np.testing.assert_array_equal(starts.setdefault(b,data['start']),data['start'])
                info = json.loads(str(data['info']))
                assert (info['arm'],info['mode'],info['seed'])==(name,mode,696000+10*b)
                games.extend(match(z,'dm') for z in data['trace'])
        assert len(games)==72
        key = name+'.'+mode
        motion,rows[key] = zip(*games)
        p = result(rows[key])
        summary['arms'][key] = dict(performance=p,motion=summarize(aggregate(motion),ref))
        print(key,p['worlds'],p['kills'],p['deaths'],round(p['kd'],3))
    for key,results in rows.items():
        for old in {'B_static.normal','B_static_sim.normal',key.split('.')[0]+'.normal'}:
            if old!=key:
                summary['deltas'][key+'-'+old] = compare(results,rows[old])
    (root/f'pooled{step}.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
