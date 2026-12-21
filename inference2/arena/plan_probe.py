"""State-only retrieval diagnostic for joint movement and view planning on Dust II.

Only context up through t=0 is used to retrieve professional continuations.
No actor receives game coordinates. This is a label feasibility check.
"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

CURRENT = 2
HORIZONS = (.5, 1, 2, 4)


def sample(row):
    with np.load(Path('/scenes')/row['file'],allow_pickle=False) as data:
        if str(data['source_sha256'])!=row['sha'] or str(data['map'])!='de_dust2':
            raise ValueError('bad demo index')
        tick,rd,ids = data['tick'],data['round'],data['steamid']
        p = data['players'].reshape(len(tick),10,9)
        valid = data['valid'].all(-1) & (p[...,7]>0) & (ids!=0)
    # Reject windows crossing a round, life, side, teleport, gap or ID change.
    ok = valid[1:] & valid[:-1] & (ids[1:]==ids[:-1]) & (p[1:,:,6]==p[:-1,:,6])
    ok &= ((np.diff(tick)==4)&(np.diff(rd)==0))[:,None]
    ok &= (np.linalg.norm(np.diff(p[...,:2],axis=0),axis=-1)<=32)
    bad = np.concatenate((np.zeros((1,10),'i'), (~ok).cumsum(axis=0)))
    t,slot = np.where((bad[80:]==bad[:-80])[::16])
    # At most one anchor per second per player. Sample poses at 2 Hz.
    t = t*16
    pose = p[t[:,None]+8*np.arange(11),slot[:,None],:4]
    team = p[t+16,slot,6]
    if not np.isfinite(pose).all() or not np.isin(team,[2,3]).all():
        raise ValueError('invalid pose')
    return pose,team


def load(index,split):
    with np.load(f'/train/dm_style_v1_{split}.npz') as pack:
        rows = [index[k] for k in pack['demos']]
    if any(r['split']!=split for r in rows):
        raise ValueError('unexpected split')
    with ThreadPoolExecutor(4) as pool:
        pose,team = (np.concatenate(a) for a in zip(*pool.map(sample,rows)))
    return pose,team,{r['series'] for r in rows}


def features(pose,team,mode):
    now = pose[:,CURRENT]
    def heading(p):
        a = np.deg2rad(p[:,3])
        return np.stack((np.sin(a),np.cos(a)),1)
    cols = [now[:,:3],team[:,None]*10000]
    if mode!='place':
        cols.append(96*heading(now))
    if mode=='history':
        for i in [0,1]:
            cols.append(.65*(pose[:,i,:2]-now[:,:2]))
            cols.append(36*heading(pose[:,i]))
    return np.concatenate(cols,1)


def outcome(bank,query,ids,extrapolate=False):
    results = {}
    coherent = True
    for step in range(1,9):
        h = step/2
        here = query[:,CURRENT]
        future = query[:,CURRENT+int(2*h)]
        if ids is None:
            move = np.zeros_like(here[:,None,:2])
            if extrapolate:
                move = (here-query[:,CURRENT-1])[:,None,:2]*step
            view = here[:,None,3]
        else:
            neighbours = bank[ids,CURRENT+int(2*h)]
            move = neighbours[...,:2]-bank[ids,CURRENT,:2]
            view = neighbours[...,3]
        error = np.linalg.norm(move-(future-here)[:,None,:2],axis=-1)
        angle = np.abs((view-future[:,None,3]+180)%360-180)
        good = (error<=128)&(angle<=25)
        coherent = coherent & good
        if h not in HORIZONS:
            continue
        results[f'{h:g}'] = dict(median_xy=round(float(np.median(error[:,0])),2),
                               median_yaw=round(float(np.median(angle[:,0])),2),
                               nearest=round(float(good[:,0].mean()),4),
                               any_of_four=round(float(good.any(-1).mean()),4),
                               path=round(float(coherent[:,0].mean()),4),
                               any_path=round(float(coherent.any(-1).mean()),4))
    return results


def main():
    index = {r['sha']:r for r in json.loads(Path('/index.json').read_text())}
    bank,side,train = load(index,'train')
    query,team,dev = load(index,'dev')
    if train&dev:
        raise ValueError('overlapping series')
    # Condition on past travel only. Do not select by future displacement.
    distance = np.linalg.norm(query[:,CURRENT,:2]-query[:,0,:2],axis=-1)
    ids = np.random.default_rng(134).permutation(np.flatnonzero(distance>=64))[:50000]
    stats = dict(train=len(bank),dev=len(query),training_series=len(train),dev_series=len(dev),
                 dev_moving=int((distance>=64).sum()),sample=len(ids))
    print(stats,flush=True)
    query,team = query[ids],team[ids]
    stats['hold'] = outcome(bank,query,None)
    stats['velocity'] = outcome(bank,query,None,extrapolate=True)
    for mode in ('place','pose','history'):
        tree = cKDTree(features(bank,side,mode))
        _,near = tree.query(features(query,team,mode),k=4,workers=6)
        assert np.all(side[near]==team[:,None])
        stats[mode] = outcome(bank,query,near)
        print(mode,stats[mode]['2'],flush=True)
        del tree
    print(json.dumps(stats,indent=2))


if __name__=='__main__':
    main()
