"""Shared 16 Hz realized-pose audit of demos, cs2.c and private client play."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from model6.mixed import native_labels
from model6.rl_dm_style import combine, describe, histogram, stats
from model6.rl_dm_habits import report as habits


def controls(keys):
    return np.stack(((keys>>9)&3, (keys>>3)&3, keys&1), -1)


def measure(pose, buttons, valid):
    if pose.shape[:2] != (len(valid)+1, valid.shape[1]):
        raise ValueError('missing pose at end of transition')
    delta = np.diff(pose, axis=0)
    live = valid & np.isfinite(delta).all(-1) & (np.linalg.norm(delta[...,:2],axis=-1)<=32)
    camera = delta[...,3:5].copy()
    camera[...,0] = (camera[...,0]+180)%360-180
    # Match the actual resolution of the demo poses. No mouse sensitivity
    # assumption, upsampling, interpolation or smoothing across resets.
    row = describe(pose, camera[:,:,None,:], buttons, live, stride=8)
    idx = row['t'][:,None]-7+np.arange(8)
    held = (buttons[idx,row['lane'][:,None],:2]!=0).any(-1)
    row['blocked'] = (held.sum(1)>=6)&(row['distance']<4)
    row['straight'] = (row['net']>.9*row['length'])
    # Separate route shape from speed. Credit a complete four seconds only
    # when all 64 steps belong to the same life and the path covers 128 units.
    prefix = np.zeros(pose.shape[:2],dtype='i')
    np.cumsum(~live, axis=0, out=prefix[1:])
    dist = np.zeros_like(prefix,dtype='d')
    np.cumsum(np.where(live,np.linalg.norm(delta[...,:2],axis=2),0.),axis=0,out=dist[1:])
    end, lane = row['t']+1, row['lane']
    begin = (end-64).clip(min=0)
    path = dist[end,lane]-dist[begin,lane]
    good = (end>=64)&(prefix[end,lane]==prefix[begin,lane])&(path>=128)
    net = np.linalg.norm(pose[end,lane,:2]-pose[begin,lane,:2],axis=-1)
    row['route'] = np.where(good,net/path.clip(min=1),-1.)
    return row


def demo(row):
    with np.load(Path('/archive/scenes')/row['file']) as data:
        if str(data['source_sha256'])!=row['sha'] or str(data['map'])!='de_dust2' or row['split']!='dev':
            raise ValueError('unexpected held-out demo')
        tick, rd, ids = data['tick'], data['round'], data['steamid']
        p = data['players'].reshape(len(tick),10,9)
        valid = data['valid'].all(-1) & (p[...,7]>0) & (ids!=0)
    ok = valid[1:] & valid[:-1] & (ids[1:]==ids[:-1]) & (p[1:,:,6]==p[:-1,:,6])
    ok &= ((np.diff(tick)==4)&(np.diff(rd)==0))[:,None]
    keys = native_labels(Path('/seven/native'), row['sha'], tick, ids)[1][:-1,...,0]
    return measure(p[...,:5], controls(keys), ok)


def pro():
    index = {r['sha']:r for r in json.loads(Path('/seven/index.json').read_text())}
    with np.load('/out/dm_style_v1_dev.npz') as data:
        rows = [index[k] for k in data['demos']]
    with np.load('/out/dm_human_v1.npz') as data:
        if {index[k]['series'] for k in data['demos']} & {r['series'] for r in rows}:
            raise ValueError('overlap between training and evaluation')
    with ThreadPoolExecutor(4) as pool:
        return combine(list(pool.map(demo, rows)))


def sim(path):
    with np.load(path) as data:
        t, r = data['trajectory'], data['records']
    valid = (r[:-1,:,4]==0) & (r[:-1,:,5]==4)
    return measure(t[...,:5], t[:-1,...,5:], valid)


def client(path, phase=0):
    rows = np.loadtxt(path, delimiter=',')
    tick = rows[:,0].astype(int)
    if (rows.shape[1]!=9 or not np.isfinite(rows).all() or tick[0]<0 or tick[-1]>=38400
            or not np.all(np.diff(tick)>0)):
        raise ValueError('unexpected server motion trace')
    seq = np.zeros((38400,9),'f')
    seq[tick] = rows
    # Each retained transition includes all intervening ticks from one lease.
    if not 0<=phase<4:
        raise ValueError('invalid sampling phase')
    seq = seq[phase:phase+(len(seq)-phase)//4*4]
    segment = seq[:,1].reshape(-1,4)
    valid = ((segment[:-1] == segment[1:,:1]).all(1)&(segment[:-1,0]>0))
    out = measure(seq[::4,None,2:7], controls(seq[:-4:4,None,7].astype(int)), valid[:,None])
    out['wall_tick'] = phase+(out['t']+1)*4
    return out


def summarize(row, refs):
    info = stats(row)
    for key, ref in refs.items():
        counts = histogram(row, key)
        a = ref/ref.sum(1,keepdims=True).clip(min=1)
        b = counts/counts.sum(1,keepdims=True).clip(min=1)
        if key=='look':
            weights = counts.sum(1)*(ref.sum(1)>=16)
            mass = a+np.roll(a,1,axis=1)+np.roll(a,-1,axis=1)
            info['heading_agreement'] = float(weights@(mass*b).sum(1)/max(1,weights.sum()))
            info['heading_support'] = float(weights.sum()/max(1,counts.sum()))
        else:
            weights = ref.sum(1)
            # If a context has no observations, report its missing mass.
            weights = weights*(counts.sum(1)>0)
            info[key+'_support'] = float(weights.sum()/ref.sum())
            info[key+'_tv'] = float(weights@(.5*np.abs(a-b).sum(1))/max(1,weights.sum()))
    info.update(habits(row))
    small = (row['net']>1)&(row['net']<=4)
    route = row['route'][row['route']>=0]
    if len(route):
        info.update(route_windows=len(route), route_efficiency=float(np.median(route)),
                    route_retrace=float((route<.25).mean()))
    info.update(direct_count=int(row['straight'][small].sum()), blocked=float(row['blocked'].mean()),
                mean_units_s=float(2*row['distance'].mean()),
                peak_p95=float(np.percentile(row['peak'],95)), large_jump=float((row['peak']>15).mean()))
    return info


def build_reference(root):
    row = pro()
    refs = {key:histogram(row,key) for key in ('camera','strafe','look')}
    np.savez_compressed(root/'human_ref.npz', **refs)
    return summarize(row,refs)


def audit(root, results, labels):
    with np.load(root/'human_ref.npz') as data:
        refs = dict(data)
    scores = {}
    for label in labels:
        if not label.isidentifier():
            raise ValueError('invalid label')
        data = json.loads((root/f'{label}.json').read_text())
        sim_rows = [sim(root/f"{label}-{r['profile']}-{r['seed']}.npz") for r in data['results']]
        scores[label] = dict(sim=summarize(combine(sim_rows),refs))
        target = results/label/'motion.csv'
        if target.is_file():
            scores[label]['client'] = summarize(client(target),refs)
    return scores


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('labels',nargs='*')
    args = parser.parse_args()
    root = Path('/media')
    if not args.labels:
        ref = build_reference(root)
        (root/'human_ref.json').write_text(json.dumps(ref,allow_nan=False))
        print(ref)
    else:
        for name,value in audit(root,Path('/results'),args.labels).items():
            (root/f'{name}-motion.json').write_text(json.dumps(value,allow_nan=False))
            print(name,{k:(v['windows'],v['direct_small_turns'],v['heading_agreement']) for k,v in value.items()})
