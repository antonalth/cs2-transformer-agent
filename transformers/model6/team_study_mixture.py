"""Audit the measured human and scripted target weights in the actual seven-map schedule."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from . import squad69_stream as feed
from .squad69_long import mouse_weights
from .team_study import ROOT


def summarize(mouse,move,primary,ticks):
    active = ticks.any(-1)
    move = (move & ticks).any(-1)
    primary = (primary & ticks).any(-1)
    delta = np.where(ticks[...,None],mouse,0.)
    distance = np.linalg.norm(delta.sum(-2),axis=-1)
    assert np.isfinite(distance).all()
    weights = mouse_weights(torch.from_numpy(delta),torch.from_numpy(ticks)).numpy()*ticks.sum(-1)
    assert np.isfinite(weights).all() and weights.sum()>0
    return dict(decisions=int(active.sum()),slots=active.size,move=int(move.sum()),primary=int(primary.sum()),
                turn20=int((distance>20).sum()),turn5=int((distance>5).sum()),
                mouse20=weights[distance>20].sum()/weights.sum(),
                mouse5=weights[distance>5].sum()/weights.sum(),
                mouse_primary=weights[primary].sum()/weights.sum())


def human(inputs):
    row,clips = inputs
    demo,mouse,keys,status = feed.load_replay(row,0)
    mask = sum(1<<int(b) for b in feed.BITS[:4])
    result = []
    for weight,(a,b,_,seats,n) in clips:
        valid = demo.valid[a:b,seats].all(-1)
        assert valid.sum()==n
        k = keys[a:b,seats][valid]
        m = mouse[a:b,seats][valid]
        s = summarize(m,(k&mask)>0,(k&1)>0,np.ones(k.shape,dtype=bool))
        s['scoped'] = int((status[a:b,seats,7][valid]>0).sum())
        result.append((weight,s))
    return result


def simulator(inputs):
    offset,idx,rank,n = inputs
    seed = 6900000+4*(offset+idx)+rank
    _,a,r,_ = feed.samples(16,8*feed.NATIVE,seed,bool((offset+idx+rank)%2),seats=5,sound=True)
    results = []
    for k in range(n):
        i = k//16*feed.NATIVE
        group = slice(i,i+feed.NATIVE),slice(k%16*5,k%16*5+5)
        actions = a[group]
        ticks = np.arange(4)<r[group][...,5,None]
        s = summarize(actions[...,:2],(actions[...,2:4]>0).any(-1),actions[...,9]>0,ticks)
        results.append((.25,s))
    return results


def pool(rows,length):
    total = defaultdict(float)
    scale = 0.
    for result in rows:
        for weight,s in result:
            scale += weight
            for key,v in s.items():
                total[key] += weight*float(v) if key.startswith('mouse') else int(v)
    assert abs(scale-length)<1e-4
    return {k:float(v/scale if k.startswith('mouse') else v/total['decisions'])
            for k,v in total.items() if k not in ('decisions','slots')} | {
            k:int(total[k]) for k in ('decisions','slots')}


def audit(length):
    assert length>0
    folder = ROOT/'committed/null_xy_deep'
    log = [json.loads(e) for e in (folder/'events.jsonl').read_text().splitlines()]
    saved = next(e for e in log if e['event']=='save' and e['step']==length)
    cfg = log[0]['config']
    rows,_,digest = feed.manifest()
    plan = feed.schedule(rows)
    assert cfg['index']==digest and hashlib.sha256(json.dumps(plan).encode()).hexdigest()==cfg['schedule']
    demos = defaultdict(list)
    for _,g in plan[:length]:
        count = sum(c[-1] for _,c in g)
        for sha,clip in g:
            demos[sha].append((clip[-1]/count,clip))
    with ProcessPoolExecutor(max_workers=3) as workers:
        h = pool(workers.map(human,[(rows[k],v) for k,v in demos.items()]),length)
        assert h['decisions']==saved['seen']
        print('human',h,flush=True)
        args = [(cfg['native_offset'],i//128,r,min(128,length-i))
                for i in range(0,length,128) for r in range(4)]
        b = pool(workers.map(simulator,args),length)
        assert b['slots']==length*1280
        print('simulator',b,flush=True)
    ratios = {share:{k:share*b[k]/(share*b[k]+(1-share)*h[k]) for k in b if k.startswith('mouse')}
              for share in (.05,.1,.25,.5)}
    print('weighted target share',ratios,flush=True)
    output = dict(steps=length,training_demos=len(demos),human=h,bot=b,bot_shares=ratios)
    (ROOT/f'mixture{length}.json').write_text(json.dumps(output,indent=2,allow_nan=False))
