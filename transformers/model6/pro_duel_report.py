"""Combat rehearsal index, held-out human camera reference, and paired FFA results."""
import argparse
import ctypes as ct
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path('/out/squad7/study19/pro19/null_xy_deep/ppo')
OUT = ROOT/'duel'
CLIP = 32


def camera(yaw_pitch,visible,valid,reset,mouse=None):
    """Eight 16-Hz view changes. Never cross an invalid pose or a cut."""
    t,p = np.where(np.lib.stride_tricks.sliding_window_view(
        valid[:-1]&valid[1:]&~reset[1:],8,axis=0)[::4].all(-1))
    i = 4*t[:,None]+np.arange(9)
    steps = ((np.diff(yaw_pitch[i,p[:,None]],axis=1)+180)%360-180 if mouse is None else
             mouse[i[:,:-1],p[:,None]].reshape(-1,32,2))
    speed = np.linalg.norm(steps,axis=2)
    length = speed.sum(1)
    net = np.linalg.norm(steps.sum(1),axis=1)
    accel = np.linalg.norm(np.diff(steps,axis=1),axis=2)
    reversal = ((steps[:,1:]*steps[:,:-1]).sum(2)<-.1).sum(1)
    contact = visible[i[:,:-1],p[:,None]].any(1)
    columns = [contact,net,length,speed.max(1),accel.max(1),reversal,net/length.clip(min=.001)]
    if mouse is not None:
        seam = np.arange(1,32)%4==0
        columns.extend((accel[:,seam].mean(1),accel[:,~seam].mean(1)))
    return np.column_stack(columns).astype('f')


def onsets(mouse,visible,one_off,valid,cut):
    """Same first-sighting rule with a complete pre/post window across domains."""
    starts = np.lib.stride_tricks.sliding_window_view(valid&~cut,24,axis=0).all(-1)
    quiet = ~np.lib.stride_tricks.sliding_window_view(visible,16,axis=0).any(-1)
    i,j = np.where(starts&quiet[:len(starts)]&one_off[16:16+len(starts)])
    frames = i[:,None]+np.arange(12,24)
    return np.linalg.norm(mouse[frames,j[:,None]].sum(-2),axis=-1)


def prepare(reference_only=False):
    from .pro_duel_metrics import contact_rows
    lib = ct.CDLL('/work/build/curriculum/libcontacts.so')
    lib.contacts.argtypes = [ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p]
    OUT.mkdir(exist_ok=True)
    index = json.loads(Path('/out/rolling67/index.json').read_bytes())
    rng = np.random.default_rng(216504)
    bank,reference,held,commands,speeds = [],[],[],[],[]
    contacts = []
    for split,n in [('train',16),('dev',24)]:
        rows = [r for r in index['items'] if r['map']=='de_dust2' and r['split']==split]
        if reference_only and split=='train':
            continue
        if reference_only:
            order = json.loads((OUT/'catalog.json').read_text())['held']
            rows = sorted(rows,key=lambda x:order.index(x['sha']) if x['sha'] in order else len(order))
            indices = range(len(order))
        else:
            indices = rng.permutation(len(rows))[:n]
        for ix in indices:
            r = rows[ix]
            with np.load(Path('/archive/scenes')/r['file']) as z, \
                 np.load(Path('/seven/native')/(r['sha']+'.npz')) as y:
                assert str(z['source_sha256'])==str(y['sha'])==r['sha']
                np.testing.assert_array_equal(z['tick'],y['tick'])
                np.testing.assert_array_equal(z['steamid'],y['ids'])
                ticks,rounds,ids = z['tick'],z['round'],z['steamid']
                players,smoke = [np.ascontiguousarray(z[k],np.float32) for k in ('players','smoke')]
                valid = z['valid'].all(-1)&(y['status'][...,7]==0)&(players[...,7]>0)
                assert players.shape==(len(valid),10,9) and smoke.shape==(len(valid),4,4)
                target = np.zeros((*valid.shape,10,3),np.float32)
                if lib.contacts(players.ctypes.data,smoke.ctypes.data,len(valid),target.ctypes.data):
                    raise RuntimeError('contact map')
                seen = (target[...,2]>0).any(-1)
                cut = np.r_[True,(np.diff(ticks)!=4)|(np.diff(rounds)!=0)|(ids[1:]!=ids[:-1]).any(1)]
                if split=='dev':
                    reset = np.broadcast_to(cut[:,None],valid.shape)
                    reference.append(camera(players[...,3:5],seen,valid,reset))
                    mouse = y['mouse']
                    contacts.append(contact_rows(target,mouse,(y['buttons']&1).any(-1),valid))
                    commands.append(camera(players[...,3:5],seen,valid,reset,mouse))
                    error = np.linalg.norm(np.degrees(np.arctan((target[...,:2]-[160.,120.])/160.)),axis=-1)
                    one = (target[...,2]>0).sum(-1)==1
                    off = one&((error>=5)&(error<30)&(target[...,2]>0)).any(-1)
                    speeds.append(onsets(mouse,seen,off,valid,reset))
                    held.append(r['sha'])
                    continue
                shots = (y['buttons']&1).any(-1)
                legal = np.lib.stride_tricks.sliding_window_view(valid&~cut[:,None],CLIP,axis=0).all(-1)
                # Keep pre-contact history. Sample once per disjoint 2 s bin per POV.
                candidates = []
                for i,j in zip(*np.where(legal[::CLIP])):
                    lo = int(i*CLIP)
                    a = seen[lo:lo+CLIP,j]
                    if a[8:].sum()<3:
                        continue
                    candidates.append([lo,int(j),np.flatnonzero(a).tolist(),int(shots[lo:lo+CLIP,j].sum())])
                rng.shuffle(candidates)
                if len(candidates)>=12:
                    bank.append(dict(sha=r['sha'],clips=candidates))
    human = np.concatenate(reference)
    if reference_only:
        assert held==json.loads((OUT/'catalog.json').read_text())['held']
        np.testing.assert_array_equal(human,np.load(OUT/'camera.npy'))
    np.save(OUT/'commands.npy',np.concatenate(commands))
    np.save(OUT/'speeds.npy',np.concatenate(speeds))
    np.save(OUT/'lengths.npy',np.array(list(map(len,reference))))
    np.save(OUT/'human_contacts.npy',np.concatenate(contacts))
    print('held-out onsets',sum(map(len,speeds)))
    if reference_only:
        return
    assert len(bank)>=8 and held and not set(held)&{r['sha'] for r in bank}
    meta = dict(train=bank,held=held,digest=index['digest'])
    (OUT/'catalog.json').write_text(json.dumps(meta))
    np.save(OUT/'camera.npy',human)
    print('catalog',len(bank),sum(len(b['clips']) for b in bank),'dev',len(held),
          'windows',len(human),'contact',human[:,0].sum())
    import torch
    cache = torch.load('/cache/visual_ffa01/1.pt',weights_only=True,map_location='cpu',mmap=True)
    print({k:list(x.shape) for k,x in cache.items() if isinstance(x,torch.Tensor)})


def capture():
    """Pin one full, atomically published production snapshot, including Adam moments."""
    import torch
    path = OUT/'parent.pt'
    for _ in range(145):
        if not path.exists():
            tmp = OUT/'snapshot.tmp'
            os.link(ROOT/'latest.pt',tmp)
            state = torch.load(tmp,map_location='cpu',weights_only=True,mmap=True)
            if state['step']>=326:
                assert state['identity']['movement']['kind']=='sticky50' and state['optimizer']['state']
                tmp.replace(path)
            else:
                tmp.unlink()
                time.sleep(5)
                continue
        state = torch.load(path,map_location='cpu',weights_only=True,mmap=True)
        with path.open('rb') as f:
            meta = dict(step=state['step'],counts=state['counts'],sha256=hashlib.file_digest(f,'sha256').hexdigest())
        (OUT/'parent.json').write_text(json.dumps(meta))
        print(meta,flush=True)
        return
    raise TimeoutError('no eligible save')


def legacy(arm):
    results = []
    for i in range(4):
        with np.load(ROOT/f'combat/step261/{arm}-{i}.npz') as raw:
            j = int(arm=='old')
            results.append(dict(trace=raw['trace'],truth=raw['truth'],
                                det=raw['targets'][...,3*j:3*j+3],actions=raw['actions'][:,:,j]))
    return {k:np.concatenate([x[k] for x in results]) for k in results[0]}


def load(folder,split='eval'):
    standard = split=='standard'
    rows = []
    for i in range(4 if standard else 2):
        with np.load(folder/f'{split}-{i}.npz') as raw:
            assert raw['seed']==(696003+10*i if standard else 36520170+100*i)
            rows.append({k:raw[k] for k in raw.files if k!='seed'})
    return {k:np.concatenate([x[k] for x in rows]) for k in rows[0]}


def parent_worlds():
    step = json.loads((OUT/'parent.json').read_text())['step']
    rows = []
    for i in range(4):
        with np.load(ROOT/f'benchmarks/step{step}/sticky50/ffa-{i}.npz') as raw:
            assert raw['seed']==696003+10*i
            with np.load(ROOT/f'combat/step261/old-{i}.npz') as older:
                np.testing.assert_array_equal(raw['initial'],older['initial'])
            rows.append(dict(initial=raw['initial'],trace=raw['trace'][:,0],
                             scores=raw['scores'],ids=raw['ids']))
    return {k:np.concatenate([x[k] for x in rows]) for k in rows[0]}


def combined_report(root):
    from .pro_duel_metrics import score,commands,intervals,contact_summary
    from .pro_temperature_report import paired
    ref = np.load(OUT/'camera.npy')
    reference = np.load(OUT/'commands.npy')
    parent = parent_worlds()
    common,base = score(parent,ref,parent=True)
    data = json.loads((root/'report.json').read_text())
    combined = dict(human=data['human'],standard=dict(parent=common,old=data['old']),fresh={},unscoped={})
    combined['human']['by_angle'] = contact_summary(np.load(OUT/'human_contacts.npy'))
    comparisons,unscoped = {},{}
    for arm in 'ABCD':
        extra = load(root/arm,'standard')
        np.testing.assert_array_equal(extra['initial'],parent['initial'])
        row,out = score(extra,ref)
        row['commands'] = commands(extra,reference)
        delta = paired(out[0],base[0])
        row['vs_parent_95'] = {k:delta[k] for k in ('kills_min','kd','damage_min')}
        combined['standard'][arm] = row
        fresh = load(root/arm,'recount')
        first = load(root/arm)
        np.testing.assert_array_equal(first['initial'],fresh['initial'])
        row,_ = score(fresh,ref)
        row['reproduced_worlds'] = int((first['trace']==fresh['trace']).all((1,2)).sum())
        combined['fresh'][arm] = row
        raw = {k:np.concatenate([fresh[k],extra[k]]) for k in extra}
        assert len(np.unique(raw['initial'],axis=0))==64
        row,counts = score(raw,ref)
        row['commands'] = commands(raw,reference)
        combined[arm],comparisons[arm] = row,counts
        filtered,unscoped[arm] = score(raw,ref,unscoped=True)
        combined['unscoped'][arm] = dict(camera=filtered['camera'],commands=commands(raw,reference,unscoped=True))
        print(arm,row['match']['kd'],row['camera']['balanced_tv'])
    combined['paired_95'] = {key:intervals(comparisons[key[0]],comparisons[key[2]])
                             for key in data['paired_95']}
    combined['unscoped']['paired_95'] = {key:{k:v for k,v in intervals(unscoped[key[0]],unscoped[key[2]]).items()
                                              if k in ('combat_tv','balanced_tv','snap_pct')}
                                         for key in ('B-A','C-A','D-A')}
    (root/'combined.json').write_text(json.dumps(combined,allow_nan=False,indent=2,default=float)+'\n')


def audit(root):
    """Read immutable saves on CPU. Check the actual updates and label mix."""
    import random
    import torch
    from . import pro_ppo as p
    from .pro_duel_data import read,SEED
    parent = torch.load(OUT/'parent.pt',mmap=True,map_location='cpu',weights_only=True)
    model = p.Learner(p.build(p.ARM,parent['identity']['seed']))
    model.load_state_dict(parent['model'],strict=True)
    drift = p.Displacement(model)
    del parent
    changes,done,settings = {},{},set()
    for arm in 'ABCD':
        state = torch.load(root/arm/'resume.pt',mmap=True,map_location='cpu',weights_only=True)
        done[arm] = state['done']
        config = state['config']
        settings.add((config['seed'],config['steps'],config['rollouts']))
        model.load_state_dict(state['model'],strict=True)
        changes[arm] = {k:v['relative_pct'] for k,v in drift.measure(model).items()}
        del state
    assert len(settings)==1
    seed,steps,rollouts = settings.pop()
    assert seed==SEED
    labels = {}
    for source in ('human','bot'):
        selected = []
        for i in range(512):
            y,keep = read(source,i)[-2:]
            assert keep[8:].any()
            selected.append(y[8:][keep[8:]])
        samples = []
        for step in range(steps*rollouts):
            if step%128==0:
                order = list(range(512))
                random.Random(seed+step//128).shuffle(order)
            i = 4*(step%128)
            samples.extend(selected[j] for j in order[i:i+4])
        a = torch.cat(samples)
        turn = a[...,:2].sum(1).norm(dim=-1).float()
        assert torch.isfinite(turn).all() and ((a[...,9]==0)|(a[...,9]==1)).all()
        labels[source] = dict(contacts=len(a),median=float(turn.median()),p95=float(turn.quantile(.95)),
                              fire_pct=float(100*(a[...,9]>0).any(-1).float().mean()))
    result = dict(done=done,planned_labels=labels,relative_pct=changes)
    print(result)
    if set(done.values())=={rollouts}:
        (root/'audit.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


def report(root,check=False):
    from .pro_duel_metrics import camera_summary,score,intervals,command_summary,commands,style
    ref = np.load(OUT/'camera.npy')
    result = dict(human={label:camera_summary(ref[ref[:,0]==seen])
                         for seen,label in enumerate(('quiet','combat'))})
    reference = np.load(OUT/'commands.npy')
    result['human']['commands'] = command_summary(reference,np.load(OUT/'speeds.npy'),reference)
    lengths = np.load(OUT/'lengths.npy')
    assert sum(lengths)==len(ref)==len(reference)
    if len(lengths)==2:
        one,two = np.split(ref,lengths.cumsum()[:-1])
        result['human']['between_demos'] = style(one,[two])[0]
    archived = {}
    for arm in ('old','sticky50'):
        raw = legacy(arm)
        values,archived[arm] = score(raw,ref)
        values['commands'] = commands(raw,reference)
        expected = json.loads((ROOT/'combat/step261/report.json').read_text())[arm]
        assert abs(values['combat']['acquire_500']-expected['encounters']['5-30']['in_range_500'])<1e-6
        assert values['match']['kills']==expected['overall']['kills']
        result[arm] = values
        print(arm,values['match']['kd'],values['camera']['balanced_tv'],values['combat']['acquire_500'])
    if check:
        if (OUT/'parent.json').exists():
            base,_ = score(parent_worlds(),ref,parent=True)
            print('production parent',base['match']['kd'],base['camera']['balanced_tv'])
        assert all(bounds==[0.,0.] for bounds in intervals(archived['old'],archived['old']).values())
        assert intervals(archived['old'],archived['sticky50'])['acquire_500'][0]>0
        pair = result['human'].get('between_demos')
        if pair:
            print('between human demos',pair['balanced_tv'],pair['combat']['mean_tv'])
        print('held-out windows',len(ref),'clean onsets',result['human']['commands']['onsets']['n'])
        for key in ('old','sticky50'):
            print(key,result[key]['commands']['combat'])
        return
    parent = json.loads((OUT/'parent.json').read_text())
    comparisons = {}
    expected_sources = dict(A=[],B=['human'],C=['bot'],D=['human','bot'])
    for arm in 'ABCD':
        folder = root/arm
        history = list(map(json.loads,(folder/'events.jsonl').read_text().splitlines()))
        cfg = history[-1]
        assert cfg['event']=='complete' and cfg['sha256']==parent['sha256'] and cfg['parent']==parent['step']
        assert cfg['arm']==arm and cfg['sources']==expected_sources[arm]
        steps = {r['index']:r for r in history if r['event']=='rollout'}
        assert list(sorted(steps))==list(range(1,cfg['rollouts']+1))
        raw = load(folder)
        design = [cfg[k] for k in ('worlds','steps','rollouts','seed','dedicated')]
        if arm=='A':
            initial,first,spec = raw['initial'],steps[1]['trace'],design
        np.testing.assert_array_equal(initial,raw['initial'])
        assert first==steps[1]['trace'] and spec==design
        for i,s in steps.items():
            assert s['seed']==28206000+100*(i-1) and s['stats'][0]==cfg['worlds']*960
            assert s['updates']>0 and set(s['focused'])==set(cfg['sources'])
        row,counts = score(raw,ref)
        row['commands'] = commands(raw,reference)
        row.update(config=cfg,ppo_steps=sum(s['updates'] for s in steps.values()),
                   decisions=sum(s['stats'][0] for s in steps.values()),
                   supervised_steps=cfg['steps']*cfg['rollouts'] if cfg['sources'] else 0)
        result[arm] = row
        comparisons[arm] = counts
        print(arm,row['match']['kills'],row['match']['deaths'],row['match']['kd'],
              row['combat']['acquire_500'],row['camera']['balanced_tv'])
    result['paired_95'] = {a+'-'+b:intervals(comparisons[a],comparisons[b])
                           for a,b in ('BA','CA','DA','DC','CB','DB')}
    (root/'report.json').write_text(json.dumps(result,allow_nan=False,indent=2,default=float)+'\n')


if __name__=='__main__':
    args = argparse.ArgumentParser()
    args.add_argument('task',choices=['prepare','report','capture','check','reference','audit','combined'])
    args.add_argument('--run')
    cfg = args.parse_args()
    if cfg.task=='prepare':
        prepare()
    elif cfg.task=='reference':
        prepare(True)
    elif cfg.task=='capture':
        capture()
    elif cfg.task=='check':
        report(OUT,True)
    elif cfg.task=='audit':
        audit(OUT/cfg.run)
    elif cfg.task=='combined':
        combined_report(OUT/cfg.run)
    else:
        report(OUT/cfg.run)
