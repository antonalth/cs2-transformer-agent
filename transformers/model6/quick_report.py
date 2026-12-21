"""Reproduce the short ablation tables from the saved rollouts and per-clip scores."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .rl_squad65_report import match,aggregate,result,summarize
from .squad69_report import contact_stats
from .quick_sensory import ARMS


def inventory():
    groups,stats = {},{}
    for split in ('train','dev'):
        files = sorted(Path('/pilot').glob(f'{split}*.pt'))
        if not files:
            return {}
        hashes = set()
        groups[split] = hashes
        h,b = 0,0
        for path in files:
            row = torch.load(path,weights_only=True,mmap=True,map_location='cpu')
            hashes.add(row['sha'])
            h += int((row['human']['ticks']>0).sum())
            b += int((row['native']['ticks']>0).sum())
        stats[split] = dict(demos=len(hashes),clips=len(files),human=h,bot=b)
    assert not groups['train']&groups['dev']
    return stats


def ci95(draws):
    return np.quantile(draws,[.025,.975]).tolist()


def report(args):
    root = Path('/out/squad7')/args.name
    data = dict(inventory=inventory(),arms={},delta_kd={},delta_dev={},worlds={})
    print(data['inventory'])
    first,results,scores = {},{},{}
    for name in (*ARMS,'archive'):
        folder = root/name
        if not folder.exists():
            continue
        rows = [json.loads(l) for l in (folder/'events.jsonl').read_text().splitlines()]
        summary = data['arms'][name] = {}
        fits = [r for r in rows if r['event']=='fit' and r['step']>=50 and r['step']<=args.steps]
        if fits:
            summary['median_ms'] = float(np.median([r['ms'] for r in fits]))
        selected = 4096 if name=='archive' else args.steps
        for row in rows:
            if row['event']=='dev' and row['step']==selected:
                summary[row['mode']] = row
                if row['mode']=='normal':
                    with np.load(folder/f'dev-{selected}-normal.npz') as z:
                        scores[name] = dict(z)
            if row['event']=='stream' and row['step']==args.steps:
                summary['parity'] = row
        sets = {}
        for path in sorted(folder.glob('dm-*.npz')):
            _,step,mode,block = path.stem.split('-')
            if (name!='archive' and int(step)!=args.steps) or int(block) not in args.blocks:
                continue
            with np.load(path) as z:
                np.testing.assert_array_equal(first.setdefault(block,z['initial']),z['initial'])
                tr = z['trace']
                assert np.isfinite(tr).all() and (tr[...,13].sum(2)==1).all()
                sets.setdefault(mode,[]).append((tr,json.loads(str(z['info']))))
        for mode,groups in sets.items():
            if len(groups)!=len(args.blocks):
                continue
            traces,infos = zip(*groups)
            traces = np.concatenate(traces)
            raw,worlds = zip(*(match(z,'dm') for z in traces))
            m = aggregate(raw)
            motion = summarize(m,m)
            reduced = {k:motion[k] for k in ('cells_4s','stopped_pct','camera_deg_s','snaps_min',
                                             'reversals_s','speed','path_efficiency','changes_s')}
            pitch = (traces[...,4]+180)%360-180
            pitch = pitch[traces[...,12]>0]
            reduced.update(pitch45=100*float((np.abs(pitch)>45).mean()),
                           pitch_abs=float(np.abs(pitch).mean()),
                           pitch_mean=float(pitch.mean()))
            summary['dm_'+mode] = dict(**result(worlds),**reduced,**contact_stats(traces),
                                        rate=sum(a['decisions'] for a in infos)/sum(a['seconds'] for a in infos))
            counts = np.asarray([[w['kills'],w['deaths']] for w in worlds])
            results[name+'_'+mode] = counts
            data['worlds'][name+'_'+mode] = counts.tolist()
            print(name,mode,{k:round(summary['dm_'+mode][k],4) for k in (
                'worlds','kills','deaths','kd','damage_min','cells_4s','stopped_pct','camera_deg_s','rate')})
    rng = np.random.default_rng(701)
    data['delta_kd'] = paired(results,rng)
    for arm,values in scores.items():
        if 'legacy' not in scores:
            break
        data['delta_dev'][arm] = {}
        for field in ('bot_hit8','bot_move','bot_angle','bot_fire_recall','bot_fire_precision'):
            x = values[field]
            ix = rng.integers(len(x),size=(10000,len(x)))
            def rate(v):
                a,b = v[ix].sum(1).T
                return a/np.maximum(b,1)
            data['delta_dev'][arm][field] = ci95(rate(x)-rate(scores['legacy'][field]))
    data['blocks'] = args.blocks
    (root/f'summary{args.steps}{args.tag}.json').write_text(json.dumps(data,indent=2,allow_nan=False))
    print(data['delta_kd'])


def paired(results,rng):
    if 'legacy_normal' not in results:
        return {}
    n = len(results['legacy_normal'])
    ix = rng.integers(n,size=(10000,n))
    def kd(v):
        kills,deaths = np.asarray(v)[ix].sum(1).T
        return kills/np.maximum(deaths,1)
    samples = {k:kd(v) for k,v in results.items()}
    return {f'{a}-{b}':ci95(x-samples[b]) for a,x in samples.items()
            for b in ('legacy_normal','pooled_normal','direct_normal') if b in samples and b!=a}


def combine(args):
    """Pool different worlds, preserving start pairs within each training seed."""
    roots = [Path('/out/squad7')/s for s in (args.name,args.other)]
    runs = [json.loads((root/f'summary{args.steps}{args.tag}.json').read_text()) for root in roots]
    assert runs[0]['inventory']==runs[1]['inventory']
    groups = sorted(runs[0]['worlds'].keys() & runs[1]['worlds'].keys())
    starts = [set(run['blocks']) for run in runs]
    assert starts[0].isdisjoint(starts[1])
    summary = dict(runs=[args.name,args.other],blocks=[sorted(g) for g in starts],
                   inventory=runs[0]['inventory'],closed={},offline={},intervals={})
    rng = np.random.default_rng(907)
    ix = [rng.integers(len(v['worlds']['legacy_normal']),size=(10000,len(v['worlds']['legacy_normal'])))
          for v in runs]
    samples = {}
    for group in groups:
        arm,mode = group.split('_',1)
        kw = [np.array(v['worlds'][group]) for v in runs]
        k,d = np.concatenate(kw).sum(0)
        a,b = sum(x[j].sum(1) for x,j in zip(kw,ix)).T
        samples[group] = a/b.clip(min=1)
        row = dict(kills=int(k),deaths=int(d),kd=k/d,worlds=sum(map(len,kw)))
        for key in ('damage_min','camera_deg_s','cells_4s','speed','stopped_pct','reversals_s',
                    'path_efficiency','snaps_min','visible_turn','first_turn','visible_pct','rate',
                    'pitch45','pitch_abs','pitch_mean'):
            row[key] = float(np.mean([v['arms'][arm]['dm_'+mode][key] for v in runs]))
        summary['closed'][group] = row
        print(group,'K/D',int(k),int(d),round(k/d,4),'reversals',round(row['reversals_s'],3))
    for group in samples:
        arm,mode = group.split('_',1)
        for other in {'legacy_normal','direct_normal','pooled_normal',arm+'_normal'}:
            if group!=other and other in samples:
                summary['intervals'][group+'-'+other] = ci95(samples[group]-samples[other])
    for arm in (*ARMS,'archive'):
        if any(arm not in v['arms'] for v in runs):
            continue
        by_seed = [v['arms'][arm] for v in runs]
        result_row = summary['offline'][arm] = {}
        for mode,values in by_seed[0].items():
            if not isinstance(values,dict) or values.get('event')!='dev' or mode not in by_seed[1]:
                continue
            result_row[mode] = {key:float(np.mean([a[mode][key] for a in by_seed]))
                                for key in values if key.startswith(('human_','bot_'))}
            result_row[mode]['loss'] = np.mean([a[mode]['loss'] for a in by_seed],0).tolist()
    (roots[0]/f'combined{args.tag}.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(summary['intervals'])


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('--other')
    parser.add_argument('--tag',default='',choices=('','_cool'))
    parser.add_argument('--steps',type=int,default=1280)
    parser.add_argument('--blocks',nargs='+',type=int,default=[71,72,73,74])
    args = parser.parse_args()
    assert args.name.isidentifier()
    if args.other:
        assert args.other.isidentifier()
        combine(args)
    else:
        report(args)
