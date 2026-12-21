"""Paired replay audit, one sample per world, and comparison to held-out human cameras."""
import argparse
import json

import numpy as np

from .pro_duel_metrics import (camera_summary,command_summary,commands,contact_summary,
                               intervals,score,style)
from .pro_duel_report import ROOT,OUT,camera
from .pro_sft_eval import GROUPS,BATCH,SEEDS,EXTRAS
from .pro_temperature_report import metrics


def training(root):
    profiles = {a:json.loads((root/f'{a}.json').read_text()) for a in 'ABCD'}
    for a,row in profiles.items():
        assert row['arm']==a and row['parent']==profiles['A']['parent']
        assert row['direct']==(a in 'CD') and row['weighted']==(a in 'BD')
        assert row['body']==profiles['A']['body'] and row['seed']==profiles['A']['seed']
        first,last = row['metrics']
        assert first['draws']==last['draws']==1024000
        assert first['sample_hash']==profiles['A']['metrics'][0]['sample_hash']
        assert first['digest']==profiles['C' if row['direct'] else 'A']['metrics'][0]['digest']
        assert last['sample_hash']==profiles['B' if row['weighted'] else 'A']['metrics'][1]['sample_hash']
    return profiles


def teachers(reference):
    """Teacher commands only. Camera perturbations are outside those commands."""
    from pathlib import Path
    import torch
    out = {}
    for name in ('visual_ffa01','visual_ffa02'):
        raw = torch.load(Path('/cache')/name/'0.pt',map_location='cpu',weights_only=True,mmap=True)
        r = raw['records'].numpy()
        mouse = raw['actions'][...,:2].float().numpy()
        rows = camera(None,r[...,0]>0,r[...,5]==4,raw['reset'].bool().numpy(),mouse)
        out[name] = command_summary(rows,None,reference)['combat']
    return out


def read(root,name,expected):
    rows = []
    for i,seed in enumerate(SEEDS):
        with np.load(root/'matches'/f'{name}-{i}.npz') as raw:
            assert raw['seed']==seed and raw['controller']==name and raw['signature']==expected
            rows.append({k:raw[k] for k in ('trace','truth','det','actions','ids','match_scores','initial')})
            assert rows[-1]['trace'].shape==(BATCH,960,19)
    return {k:np.concatenate([x[k] for x in rows]) for k in rows[0]}


def factorial(counts):
    # Reuse the same resampled world indices for the four arms in each draw.
    n = len(counts['A'][1])
    ix = np.random.default_rng(20261220).integers(n,size=(10000,n))
    samples = {}
    for a in 'ABCD':
        world,events = counts[a][:2]
        row = metrics(world,ix)
        values = metrics(world)
        measures = [np.r_[values[k],row[k]] for k in ('kd','damage_min')]
        c = np.vstack((events.sum(0),events[ix].sum(1)))
        samples[a] = np.column_stack((*measures,100*c[:,1:]/c[:,:1].clip(min=1)))
    out = {}
    for name,effect in [('xy',(.5*(samples['C']+samples['D']-samples['A']-samples['B']))),
                        ('success',(.5*(samples['B']+samples['D']-samples['A']-samples['C']))),
                        ('interaction',samples['D']-samples['C']-samples['B']+samples['A'])]:
        out[name] = {k:[v[0],*np.quantile(v[1:],[.025,.975])] for k,v in
                     zip(('kd','damage_min','acquire_500','damage_500'),effect.T,strict=True)}
    return out


def report(root,partial,vision):
    profiles = training(root)
    ref = np.load(OUT/'camera.npy')
    reference = np.load(OUT/'commands.npy')
    human = {label:camera_summary(ref[ref[:,0]==seen]) for seen,label in enumerate(('quiet','combat'))}
    human['commands'] = command_summary(reference,np.load(OUT/'speeds.npy'),reference)
    human['by_angle'] = contact_summary(np.load(OUT/'human_contacts.npy'))
    lengths = np.load(OUT/'lengths.npy')
    assert sum(lengths)==len(ref)==len(reference)
    if len(lengths)==2:
        one,two = np.split(ref,lengths.cumsum()[:-1])
        human['between_demos'] = style(one,[two])[0]
    starts = None
    results,counts = {},{}
    for name in sum(GROUPS,())+(EXTRAS if vision else ()):
        if partial and not all((root/'matches'/f'{name}-{i}.npz').exists() for i in range(len(SEEDS))):
            continue
        if name in ('old','parent'):
            expected = 'dm112_habits/40' if name=='old' else profiles['A']['parent']['sha256']
        else:
            expected = profiles[name[0]]['metrics'][0 if name=='C_first' else 1]['digest']
        raw = read(root,name,expected)
        if starts is None:
            starts = raw['initial']
            assert len(np.unique(starts,axis=0))==len(starts)==64
        np.testing.assert_array_equal(raw['initial'],starts)
        row,counts[name] = score(raw,ref,unscoped=True)
        row['commands'] = commands(raw,reference,unscoped=True)
        view = (raw['truth'][:,:,1:,2]>0).any(-1)
        if name!='old':
            active = raw['det'][...,2]>0
            row['gate'] = dict(on=100*active.mean(),recall=100*active[view].mean(),
                               false_positive=100*active[~view].mean(),precision=100*view[active].mean())
        results[name] = row
        print(name,*(round(float(x),3) for x in (row['match']['kd'],row['combat']['acquire_500'],
                   row['camera']['balanced_tv'],row['commands']['combat']['boundary_ratio'])),flush=True)
        del raw
    pairs = [(a,b) for a in 'ABCD' for b in ('parent','old')]
    pairs += [('parent','old'),('B','A'),('C','A'),('D','B'),('D','C')]
    pairs += [(a+'_'+mode,b) for a in 'CD' for mode in ('mouse','trigger','keys') for b in (a,'parent')]
    pairs += [(a,b) for a in EXTRAS for b in ('C','old','parent')]
    ci = {f'{a}-{b}':intervals(counts[a],counts[b]) for a,b in pairs if a in counts and b in counts}
    effects = factorial(counts) if all(a in counts for a in 'ABCD') else {}
    output = dict(seeds=SEEDS,worlds_per_seed=BATCH,training=profiles,human=human,teachers=teachers(reference),
                  policies=results,paired_95=ci,factorial=effects)
    path = root/('progress.json' if partial else 'report.json')
    path.with_suffix('.tmp').write_text(json.dumps(output,indent=2,allow_nan=False,default=float)+'\n')
    path.with_suffix('.tmp').replace(path)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--partial',action='store_true')
    parser.add_argument('--probe',action='store_true')
    parser.add_argument('--vision',action='store_true')
    args = parser.parse_args()
    assert args.name.isidentifier()
    if args.probe:
        from .pro_sft_probe import probe
        probe(ROOT/'sft326'/args.name)
    else:
        report(ROOT/'sft326'/args.name,args.partial,args.vision)
