"""Measure label density and short corrections on a fixed sample of training data."""
import ctypes as ct
import json
from pathlib import Path

import numpy as np
import torch


def openings(labels,valid,scene):
    """Track one identified opposing demo seat from a new sighting up to 500 ms."""
    seen = labels[...,2]>0
    counts = seen.sum(-1)
    tick,team = scene['tick'],scene['steamid']
    broken = ((np.diff(tick)!=4)|(np.diff(scene['round'])!=0)|(team[1:]!=team[:-1]).any(1))
    cut = np.r_[True,broken][:,None] | ~valid
    frame = np.arange(len(valid))[:,None]
    latest = np.maximum.accumulate(np.where((counts>0)|cut,frame,-100),axis=0)
    f,p = np.where(valid&(counts==1)&(frame-np.roll(latest,1,axis=0)>16)&(frame+8<len(valid)))
    k = seen[f,p].argmax(-1)
    window = f[:,None]+np.arange(9)
    trace = labels[window,p[:,None],k[:,None]]
    usable = ~np.maximum.accumulate(cut[window,p[:,None]],axis=-1)
    errors = np.linalg.norm(np.degrees(np.arctan((trace[...,:2]-[160.,120.])/160.)),axis=-1)
    test = (errors[:,0]>=5)&(errors[:,0]<30)
    return np.minimum.accumulate(np.where(usable&(trace[...,2]>0),errors,100.),axis=-1)[test]


def human(n,events,momentum):
    lib = ct.CDLL('/work/build/curriculum/libcontacts.so')
    lib.contacts.argtypes = [ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p]
    rows = json.loads(Path('/seven/index.json').read_text())
    dust = [r for r in rows if r['split']=='train' and r['map']=='de_dust2']
    for i in np.random.default_rng(20261220).permutation(len(dust))[:n]:
        row = dust[i]
        with np.load(Path('/archive/scenes')/row['file']) as scene, \
             np.load(Path('/seven/native')/(row['sha']+'.npz')) as controls:
            assert scene['source_sha256']==controls['sha']==row['sha']
            np.testing.assert_array_equal(scene['tick'],controls['tick'])
            np.testing.assert_array_equal(scene['steamid'],controls['ids'])
            valid = scene['valid'].all(-1)&(controls['status'][...,7]==0)
            players = np.ascontiguousarray(scene['players'],np.float32)
            smoke = np.ascontiguousarray(scene['smoke'],np.float32)
            assert players.shape==(len(valid),10,9) and smoke.shape==(len(valid),4,4)
            labels = np.zeros((*valid.shape,10,3),np.float32)
            if lib.contacts(players.ctypes.data,smoke.ctypes.data,len(valid),labels.ctypes.data):
                raise ValueError('map loading failed')
            events.append(openings(labels,valid,scene))
            mouse = controls['mouse'].sum(2)
            pairs = valid & np.roll(valid,1,axis=0)
            pairs[0] = False
            pairs[1:] &= ((np.diff(scene['tick'])==4)&(np.diff(scene['round'])==0))[:,None]
            pairs[1:] &= (scene['steamid'][1:]==scene['steamid'][:-1]).all(1)[:,None]
            seen = labels[...,2]>0
            pair = pairs & (seen.sum(-1)==1)
            before = np.roll(mouse,1,axis=0)[pair]
            now = mouse[pair]
            goal = np.degrees(np.arctan((labels[pair][seen[pair]][:,:2]-[160.,120.])/[160.,-160.]))
            error = np.linalg.norm(goal,axis=1)
            delta = error-np.linalg.norm(goal-now,axis=1)
            invert = (before*goal).sum(1)<0
            momentum.append(np.column_stack([error,delta,np.linalg.norm(before,axis=1),
                                              invert,(before*now).sum(1)>0]))
            move = mouse[valid]
            fire = ((controls['buttons'][valid]&1)>0).any(1)
            yield labels[valid],move,fire,None


def bots():
    # The refinement loader skips shard zero.
    path = Path('/cache/visual_ffa01')
    for i in range(1,json.loads((path/'index.json').read_text())['shards']):
        raw = torch.load(path/f'{i}.pt',map_location='cpu',weights_only=True,mmap=True)
        valid = raw['records'][...,5].numpy()==4
        labels = raw['labels'].numpy()[valid]
        actions = raw['actions'].numpy()[valid]
        yield labels[...,:3],actions[...,:2].sum(1),actions[...,9].any(1),labels[...,3].any(1)


def summarize(batches):
    a = []
    counts = np.zeros(3,dtype=np.int64)
    for label,move,fire,chosen in batches:
        seen = label[...,2]>0
        mask = seen.sum(1)==1
        counts += [len(move),seen.any(1).sum(),mask.sum()]
        # Pinhole-angle approximation from the projected eye. Same metric
        # for both sources. Does not account for recoil, head motion or pitch.
        offset = label[mask][seen[mask]][:,:2]-[160.,120.]
        goal = np.degrees(np.arctan(offset/[160.,-160.]))
        error = np.linalg.norm(goal,axis=1)
        gain = error-np.linalg.norm(goal-move[mask],axis=1)
        chosen = np.ones_like(mask) if chosen is None else chosen
        a.append(np.column_stack([error,gain,fire[mask],chosen[mask]]))
    error,gain,fire,chosen = np.concatenate(a).T
    out = dict(sources=len(a),valid=int(counts[0]),exposed=int(counts[1]),single=int(counts[2]))
    for key,mask in [('near',error<=2),('5-30',(error>=5)&(error<30))]:
        for suffix,selected in [('',mask),(' selected',mask&(chosen==1))]:
            x = gain[selected]
            out[key+suffix] = dict(n=len(x),gain=float(x.mean()),median=float(np.median(x)),
                    closer=float((x>0).mean()),half=float((x>=.5*error[selected]).mean()),
                    fire=float(fire[selected].mean()))
    return out


if __name__=='__main__':
    report = {}
    events,momentum = [],[]
    for name,batches in [('bot',bots()),('human',human(16,events,momentum))]:
        report[name] = summarize(batches)
    error,delta,speed,invert,follows = np.concatenate(momentum).T
    for key,subset in [('reverse',(speed>=.5)&(invert>0)),('start',speed<.5)]:
        ix = subset&(error>=5)&(error<30)
        report[key] = dict(n=int(ix.sum()),correction=float(delta[ix].mean()),
                           follows=float(follows[ix].mean()),closer=float((delta[ix]>0).mean()))
        print(key,report[key])
    track = np.concatenate(events)
    report['demo_acquisition'] = dict(n=len(track),within_2deg=(track<=2).mean(0).tolist(),
                                      within_5deg=(track<=5).mean(0).tolist())
    print(json.dumps(report['demo_acquisition']))
    file = Path('/out/squad7/study19/pro19/null_xy_deep/ppo/combat/supervision.json')
    file.parent.mkdir(parents=True,exist_ok=True)
    file.write_text(json.dumps(report,indent=2)+'\n')
