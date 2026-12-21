"""Paired 20-second behavior and 24-player simulator evaluation for Model 6.3."""
import base64
import json

import numpy as np
import torch

from .executor import relative
from .executor_report import bootstrap
from .rl_dm_routes import ROUTES, cell
from .roam import PREVIOUS, PLANNERS, EXECUTORS, Navigator, HORIZONS
from .routes import tokens,decode,select
from .roam_live import EMPTY, DM_TRIALS, GROUPS
from .route_report import paths, inventory, reversals, deathmatch
from .route_dm import SEEDS
from .slow_report import load


def measures(pose,keys,ticks,target,library):
    """Time is the second axis. Ended episodes stay stopped and count as failures."""
    n,t = keys.shape[:2]
    xy = pose[...,:2]
    steps = np.linalg.norm(np.diff(xy,axis=1),axis=-1)
    dist = np.linalg.norm(xy-xy[:,:1],axis=-1)
    err = np.linalg.norm(xy-target[...,:2],axis=-1)
    angle = ((np.diff(pose[...,3],axis=1)+180)%360)-180
    turn = np.abs(angle)
    valid = (np.arange(t)+1)*4<=ticks[:,None]
    pairs = valid[:,:-1]&valid[:,1:]
    changes = reversals(keys.transpose(1,0,2),pairs.T)
    chain = paths(pose.transpose(1,0,2),valid.T,library)
    # A failure to make progress while actively commanding movement is different
    # from waiting. Use pose samples and the first native key sample per decision.
    drive = ((keys>0)&(keys<3)).any(-1).reshape(n,-1,16).mean(-1)
    walking = steps.reshape(n,-1,16).sum(-1)
    jammed = ((drive>=.75)&(walking<24)).mean(-1)
    waits = (walking<24).mean(-1)
    span = np.arange(0,t-63,16)[:,None]+np.arange(65)
    windows = xy[:,span]
    length = steps[:,span[:,:-1]].sum(-1)
    straight = np.linalg.norm(windows[:,:,-1]-windows[:,:,0],axis=-1)
    halted = np.linalg.norm(windows-windows[:,:,:1],axis=-1).max(-1)<64
    moving = length>=128
    eff = straight/np.maximum(length,1.)
    def ratio(a,b):
        return a/np.maximum(b,1)
    def unique(a):
        return np.array([len(np.unique(x))-1 for x in cell(a)])
    visits = cell(xy)
    desired = cell(target[...,:2])
    # Compare destinations only. Every pair trivially shares the spawn cell.
    overlap = np.array([len(set(a).intersection(b))-1 for a,b in zip(visits,desired)])
    shared = overlap/np.maximum(np.array([len(np.unique(x))-1 for x in desired]),1)
    metrics = dict(travel=steps.sum(1),displacement=dist[:,-1],radius=dist.max(1),cells=unique(xy),
        stopped=halted.mean(1),jammed=jammed,waiting=waits,failed=(ticks<t*4).astype(float),
        efficiency=ratio((eff*moving).sum(1),moving.sum(1)),
        retracing=ratio(((eff<.25)&moving).sum(1),moving.sum(1)),
        shared_cells=overlap,recall=shared,no_route=(moving.sum(1)==0).astype(float),
        switches=16*ratio(changes['boundary_changes']+changes['interior_changes'],
                            changes['boundary']+changes['interior']),
        reverts=16*ratio(changes['reverted'],changes['triples']),
        near=ratio(changes['boundary_changes'],changes['boundary']),
        between=ratio(changes['interior_changes'],changes['interior']),
        yaw_per_s=turn.sum(1)/20,jerk=np.abs(np.diff(angle,axis=1)).mean(1),
        ade=err[:,8::8].mean(1),close=(err[:,8::8]<=192).mean(1),**chain)
    for sec in (5,10,15,20):
        end = sec*16
        metrics['error'+str(sec)] = err[:,end]
        metrics['cells'+str(sec)] = unique(xy[:,:end+1])
        metrics['walk'+str(sec)] = steps[:,end-80:end].sum(1)
    return {k:torch.from_numpy(v.astype('d')) for k,v in metrics.items()}


@torch.no_grad()
def forecast(root,split,ref):
    """Supervised forecast accuracy on the last demonstration frame before takeover."""
    data = torch.cat([load(root/f'{split}{g}.pt')['h'][:,:712] for g in range(4)])
    target = relative(ref[:,:1],ref[:,[16*s for s in HORIZONS]])[...,:2]
    near = relative(ref[:,:1],ref[:,8:33:8])[...,:2]
    def errors(v):
        return (target-v).norm(dim=-1).mean(0).tolist()
    result = dict(stationary=errors(0.))
    for arm in PLANNERS:
        net = Navigator().eval()
        net.load_state_dict(load(root/f'{arm}.pt')['state'])
        for seconds in (44,4,0):
            x = tokens(data[:,-(seconds*16+8):])
            h = net.policy(x)[0][:,-1]
            logits = net.rank(h)
            bank = net.templates+net.delta(h).unflatten(-1,(8,20))
            rerank = .5*logits+net.scores(h,bank)
            prob = (rerank/.85).softmax(-1)
            idx,new = logits.argmax(-1),rerank.argmax(-1)
            if seconds==44:
                complete = new
            def error(choice):
                return float((decode(select(bank,choice))[...,:2]-near).norm(dim=-1).mean())
            output = dict(first=error(idx),ranked=error(new),
                          changed=float((idx!=new).float().mean()),
                          truncation=float((complete!=new).float().mean()),
                          p_max=float(prob.max(-1).values.mean()))
            if arm=='long':
                pred = net.goals(h).unflatten(-1,(3,2))*h.new_tensor([450.,700.,1050.])[:,None]
                output['far'] = errors(pred)
            result[f'{arm}_{seconds}'] = output
    return result


def neighbors(pool,side,ref,team):
    """Pick up to five other demonstrations per start using the first pose only."""
    starts = pool[:,0]
    zones = cell(starts[:,:2])
    for x,s in zip(ref[:,0],team):
        delta = starts-x
        dist = np.linalg.norm(delta[:,:2],axis=1)
        yaw = np.abs((delta[:,3]+180)%360-180)
        match = (side==s)&(zones==cell(x[:2]))&(dist<=96)&(np.abs(delta[:,2])<=48)&(yaw<=30)
        ids = np.flatnonzero(match)
        yield ids[np.argsort(dist[ids]/96+yaw[ids]/30,kind='stable')[:5]]


def human_reference(root,split,ref,measured,names):
    """What if another recorded player had a similar start? Diagnostic use only."""
    xs = [load(root/f'train{i}.pt') for i in range(4)]
    pool = np.concatenate([d['pose'][:,704:1025].numpy() for d in xs])
    side = np.concatenate([d['init'][:,1,6].numpy() for d in xs])
    team = np.concatenate([load(root/f'{split}{i}.pt')['init'][:,1,6].numpy() for i in range(4)])
    ref = ref.numpy()
    keep,other,counts = [],[],[]
    for i,ids in enumerate(neighbors(pool,side,ref,team)):
        if not len(ids):
            continue
        keep.append(i)
        counts.append(len(ids))
        p = pool[ids]
        zones = cell(p[...,:2])
        target = set(cell(ref[i,:,:2]))
        distance = np.linalg.norm(p[..., :2]-ref[i,:,:2],axis=2)
        shared = [len(set(v)&target)-1 for v in zones]
        other.append([distance[:,0].mean(),distance[:,8::8].mean(),distance[:,-1].mean(),
                      np.mean(shared),np.mean([len(set(v))-1 for v in zones])])
    if not keep:
        return dict(starts=0)
    stats = ['offset','ade','error20','shared_cells','cells']
    peer = dict(zip(stats,torch.tensor(np.asarray(other).T),strict=True))
    ci = bootstrap([names[i][0] for i in keep])
    data = {}
    for case in ('human','mix','rank','rank2','D','B','rankSoft','oracleCarry','longHot','preserve','uniform'):
        values = {k:measured[case][k][keep] for k in stats[1:]}
        data[case] = dict(mean={k:float(v.mean()) for k,v in values.items()},
                          delta={k:ci(v,peer[k]) for k,v in values.items()})
    return dict(starts=len(keep),pairs=sum(counts),series=len({names[i][0] for i in keep}),
                reference={k:float(v.mean()) for k,v in peer.items()},models=data)


def navigation(root,split):
    base = load(root/f'{split}_control.pt')
    ref = base['human']
    n = len(ref)
    results = dict(human=dict(pose=ref[:,1:],keys=base['keys'],ticks=torch.full((n,),1280)))
    for group in GROUPS:
        pack = load(root/f'{split}_{group}.pt')
        if (pack['snapshots']!=base['snapshots'] or pack['names']!=base['names'] or
                not torch.equal(ref,pack['human']) or not torch.equal(base['keys'],pack['keys'])):
            raise ValueError('inconsistent initial condition')
        if set(pack['results'])!=set(GROUPS[group]):
            raise ValueError('incomplete rollout group')
        results.update(pack['results'])
    if len(results)!=len(EMPTY)+1:
        raise ValueError('duplicates')
    with np.load(ROUTES,allow_pickle=False) as data:
        library = data['chains'][data['counts']>=3]
    ci = bootstrap([a[0] for a in base['names']])
    measures_by_case,summary,series,cadence = {},{},{},{}
    for name,row in results.items():
        p = torch.cat((ref[:,:1],row['pose']),1)
        if p.shape!=ref.shape or not torch.isfinite(p).all():
            raise ValueError('trajectory shape or contents')
        m = measures(p.numpy(),row['keys'].numpy(),row['ticks'].numpy(),ref.numpy(),library)
        live = (np.arange(2,321)[:,None]*4<=row['ticks'].numpy()[None])
        period = EMPTY[name].period if name in EMPTY else 2
        cadence[name] = timing(phases(row['keys'].numpy().transpose(1,0,2),live,period))
        measures_by_case[name] = m
        summary[name] = {k:float(v.mean()) for k,v in m.items()}
        # Every fourth frame, in the local starting frame. No absolute map coordinates.
        path = relative(ref[:,:1],p[:,::4])
        series[name] = path[...,[1,0,3]].round().int().tolist()
    controls = {'oracleCarry':['oracle'],'oraclePrev':['oracle'],'long':['short','carry'],
                'long2':['carry2'],'rank':['short','long','rankCold','rankRecent'],
                'rank2':['long2','rank'],'rankHold':['rank'],'rankDwell':['rank'],
                'rankMode':['rank'],'carry2':['carry'],'carry':['prev'],
                'rankSoft':['rank'],'carrySoft':['carry'],
                'longHot':['rank','long'],'uniform':['rank','long'],'preserve':['rank','long'],
                'shortRank':['short','rank'],'join':['rank'],'joinSoft':['rankSoft','join'],
                'joinLight':['rank'],'joinStrong':['rank']}
    paired = {}
    for a,m in measures_by_case.items():
        if a=='human':
            continue
        comparisons = ['human','mix']+controls.get(a,[])
        if EMPTY[a].plan=='':
            comparisons.append(EMPTY[a].base)
        for b in comparisons:
            if a!=b:
                paired[a+' - '+b] = {k:ci(v,measures_by_case[b][k]) for k,v in m.items()}
    (root/f'{split}-paths.json').write_text(json.dumps(series,separators=(',',':'),allow_nan=False))
    # Fixed local orientations, with position deltas at 4 Hz for lightweight replay.
    traces = {}
    for name in ('human','B','BSoft','D','DSoft','visual','mix','carry','long','rank','rank2','rankSoft','oracle','oracleCarry'):
        full = np.asarray(series[name])
        xy = np.diff(full[...,:2],axis=1)
        scale = max(1,int(np.ceil(np.abs(xy).max()/127)))
        pos = np.rint(full[...,:2]/scale).astype(int)
        heading = np.rint(full[:,1:,2:]/2)
        packed = np.concatenate((np.diff(pos,axis=1),heading),axis=2)
        if np.abs(packed).max()>127:
            raise ValueError('replay range')
        traces[name] = [scale,base64.b64encode(packed.astype('int8').tobytes()).decode()]
    (root/f'{split}-replay.json').write_text(json.dumps(traces,separators=(',',':'))+'\n')
    training = {}
    for arm in EXECUTORS+PLANNERS:
        training[arm] = {k:v for k,v in load(root/f'{arm}.pt').items() if k!='state'}
    idle = (ref[:,8::8,:2]-ref[:,:1,:2]).norm(dim=-1).mean()
    return dict(models=summary,paired=paired,inventory=inventory(root),training=training,
                idle_ade=float(idle),stationary_demos=int((measures_by_case['human']['cells']==0).sum()),
                forecast=forecast(root,split,ref),timing=cadence,
                neighbors=human_reference(root,split,ref,measures_by_case,base['names']),
                starts=n,seconds=20,prior_seconds=44)


def dm_controls(a):
    controls = {'prev':['bc_mix1'],'carry':['bc_mix1','prev'],'short':['carry'],
                'long':['carry','short'],'rank':['long','short'],'rank2':['rank'],
                'rankHold':['rank','Dconfirm'],'rankDwell':['rank','Ddwell'],
                'rankSoft':['rank','DSoft'],'carrySoft':['carry','DSoft'],
                'longHot':['rank','long'],'uniform':['rank','long'],'preserve':['rank','long'],
                'shortRank':['short','rank'],'join':['rank'],'sticky':['rank'],'both':['rank','sticky','join'],
                'bothSoft':['rank','rankSoft','both']}
    return ['B','D','C','mix1']+controls.get(a,[])


def phases(keys,valid,period):
    """Split the first two samples of each segment into selection and continuation."""
    changed = (keys[:-1]!=keys[1:]).any(-1)
    valid = valid & (keys[:-1]!=3).all(-1) & (keys[1:]!=3).all(-1)
    tick = np.arange(1,len(keys))[:,None]
    near = tick%8<2
    choice = tick%(8*period)<2
    out = {}
    for k,mask in [('selection',choice),('continuation',near&~choice),('interior',~near)]:
        subset = valid&mask
        out[k] = (int((changed&subset).sum()),int(subset.sum()))
    return out


def timing(row):
    return {k:float(n/d) if d else None for k,(n,d) in row.items()}


def dm_timing(folder,name):
    period = DM_TRIALS[name].period if name in DM_TRIALS else (4 if name=='fine2' else 2)
    counts = {}
    for seed in SEEDS:
        with np.load(folder/f'matches_{name}'/f'{seed}.npz',allow_pickle=False) as raw:
            rec = raw['records']
            live = (rec[:-1,:,4]==0)&(rec[:-1,:,5]==4)
            for key,nums in phases(raw['signals'][...,1:3],live,period).items():
                counts[key] = counts.get(key,0)+np.array(nums)
    return timing(counts)


def report(root,args):
    torch.set_num_threads(4)
    if args.arm=='dm':
        split = 'dm'
        compare = {n:root.parent/PREVIOUS for n in
                   ('parent','B','C','D','travel','score','bc_mix1','mix1','fine2','bc_mean1')}
        compare.update({n:root for n in DM_TRIALS})
        result = deathmatch(root,compare,dm_controls)
        result['timing'] = {k:dm_timing(compare[k],k) for k in result['models']}
        if result['missing']:
            print('Partial report. Missing',*result['missing'])
        fields = ['kd','kills_per_min','rank','destinations','reverts_per_s','changes','direct']
    else:
        split = args.split
        result = navigation(root,split)
        fields = ['travel','displacement','cells','stopped','jammed','reverts','yaw_per_s','ade']
    print('model',*fields)
    for k,v in result['models'].items():
        print(k,*[round(v[f],3) for f in fields])
    (root/f'{split}-report.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
