"""Audio diagnostics. Compare 16 Hz vs 64 Hz steps and validate transfer to recorded sound."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random

import numpy as np
from demoparser2 import DemoParser

from .sound_cues import clock_steps
from .sound_events import Strides

ROOT = Path('/reports')


def hits(a,b,tol):
    i=j=n=0
    while i<len(a) and j<len(b):
        if a[i]-tol>b[j]:
            j+=1
        elif a[i]+tol<b[j]:
            i+=1
        else:
            i+=1
            j+=1
            n+=1
    return n


def steps(row):
    p=DemoParser('/archive/demos/'+row['sha']+'.dem')
    d=dict(p.parse_events(['player_sound'])).get('player_sound')
    if d is None or not d.step.any():
        return Counter(no_markers=1)
    events={int(uid):np.sort(g.tick.to_numpy()) for uid,g in d[d.step].groupby('user_steamid')}
    df=p.parse_ticks(['X','Y','is_airborne','duck_amount','health'])
    players={int(uid):g.sort_values('tick') for uid,g in df.groupby('steamid')}
    with np.load('/archive/scenes/'+row['file']) as z:
        poses,ts,ids=z['players'],z['tick'],z['steamid']
    starts=np.flatnonzero(np.r_[True, (np.diff(ts)!=4)|(ids[1:]!=ids[:-1]).any(1)])
    c=Counter(matches=1)
    for start,stop in zip(starts,[*starts[1:],len(ts)]):
        if stop-start<16:
            continue
        lo,hi=int(ts[start]),int(ts[stop-1])
        old=[[] for _ in range(10)]
        stride=Strides(10)
        changed=np.zeros(10,bool)
        for t in range(start+1,stop):
            for j in stride.advance(poses[t-1],poses[t],changed):
                old[j].append(int(ts[t]))
        for j,uid in enumerate(ids[start]):
            uid=int(uid)
            times=events.get(uid,np.empty(0,int))
            truth=times[(times>lo)&(times<=hi)].tolist()
            g=players[uid]
            sub=g.iloc[g.tick.searchsorted(lo):g.tick.searchsorted(hi+1)]
            ticks=sub.tick.to_numpy()
            ground=(sub.health.to_numpy()>0)&~sub.is_airborne.to_numpy(dtype=bool,na_value=True)
            valid=ground & np.roll(ground,1)&(np.diff(ticks,prepend=-2)==1)
            speed=np.linalg.norm(np.diff(sub[['X','Y']].to_numpy(),axis=0,prepend=np.nan),axis=1)*64
            new=ticks[clock_steps(ticks,speed,valid,sub.duck_amount.to_numpy()>=.3)].tolist()
            c['truth']+=len(truth)
            for k,output in [('old',old[j]),('new',new)]:
                c[k]+=len(output)
                for tol in (2,4,8):
                    c[k+str(tol)]+=hits(truth,output,tol)
    return c


def cadence():
    items=json.loads(Path('/out/rolling67/index.json').read_text())['items']
    train=[r for r in items if r['split']=='train']
    # Extra matches, excluding first 18 used to identify the two cadences.
    rng=random.Random(4345)
    rows=[r for m in sorted(set(r['map'] for r in train))
          for r in rng.sample([r for r in train[18:] if r['map']==m],4)]
    with ProcessPoolExecutor(6) as pool:
        return dict(sum(pool.map(steps,rows),Counter()))


def probe():
    """Train balanced linear probes on audio features. All testing uses the real channels."""
    def read(name):
        with np.load(ROOT/(name+'.npz'),allow_pickle=False) as z:
            return z['events'],z['acoustic'],set(z['demos'])
    result={}
    test,geo,test_ids=read('legacy_fresh')
    ref,g,train_ids=read('legacy_probe')
    for profile,source in (('legacy','legacy_probe'),('physics','physics_probe2'),
                           ('balanced','balanced_probe'),('steam','steamphysics_probe'),
                           ('steam_fit','steambalanced_nativeprobe'),
                           ('recorded','legacy_probe')):
        train,_,ids=read(source)
        # Use the same event windows and geometric labels in every condition,
        # even if a particular rendering missed an event.
        if ids!=train_ids or not np.array_equal(train[:,:16],ref[:,:16]):
            raise ValueError('probe training windows differ across profiles')
        if train_ids & test_ids:
            raise ValueError('overlap between training and test matches')
        def features(x,ctx,task,real):
            _,_,pan,dist,lift=x[:,:5].T
            use=np.isfinite(ctx).all(1)&(lift>=6)&(ctx[:,4]==1)
            if task=='side':
                label=pan>0
                use &= np.abs(pan)>.5
            if task=='front':
                label=ctx[:,2]>0
                use &= np.abs(ctx[:,2])>.5
            if task=='above':
                height=ctx[:,3]+np.where(x[:,0]>0,4,44)
                label=height>0
                use &= np.abs(height)>60
            if task=='blocked':
                label=ctx[:,0]>0
            if task=='near':
                label=dist<np.where(x[:,0]>0,1100,550)
            # dB level, ear contrast, lag and eight band energies. No event ID or pose.
            a=x[:,5:16] if real else x[:,16:27]
            return np.c_[a,np.abs(a[:,1:3])][use],label[use]
        result[profile]={}
        for task in ('side','front','above','blocked','near'):
            a,y=features(train,g,task,profile=='recorded')
            b,z=features(test,geo,task,True)
            m,s=a.mean(0),a.std(0).clip(.01)
            def design(f):
                return np.c_[(f-m)/s,np.ones(len(f))]
            d=design(a)
            w=np.where(y,.5/y.mean(),.5/(1-y.mean()))
            beta=np.linalg.solve((d.T*w)@d+np.eye(d.shape[1])*10,(d.T*w)@(y*2.-1))
            pred=design(b)@beta>0
            score=(pred[z].mean()+(~pred[~z]).mean())*.5
            result[profile][task]=dict(train=len(a),test=len(b),positive=int(z.sum()),balanced=float(score))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('check',choices=['cadence','probe'])
    args=parser.parse_args()
    output=(cadence if args.check=='cadence' else probe)()
    print(output)
    (ROOT/('audio_'+args.check+'.json')).write_text(json.dumps(output,indent=2,allow_nan=False))
