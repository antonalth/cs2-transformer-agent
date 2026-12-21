"""Paired replay and camera measures for the original 23M policy and both C-first fits."""
import argparse
import json

import numpy as np

from .pro_duel_metrics import (camera_summary,command_summary,commands,intervals,score,
                               group_seats,hist,tv)
from .pro_duel_report import ROOT,OUT,camera
from .pro_sft_pair import start,profile,OLD,ARMS


def matches(root,mode,arm,signature):
    data = []
    parity = []
    for rank in range(4):
        seed,n,archive = start(mode,rank)
        archived = arm=='sft10' and mode=='ffa'
        path = archive if archived else root/'matches'/f'{mode}-{arm}-{rank}.npz'
        with np.load(path) as a:
            assert a['seed']==seed and a['signature']==signature
            assert a['controller']==('C_first' if archived else arm)
            row = {k:a[k] for k in ('initial','trace','truth','ids','match_scores','actions','det')}
        assert len(row['initial'])==n
        with np.load(archive) as b:
            np.testing.assert_array_equal(b['initial'],row['initial'])
            if arm=='original23' and mode=='tdm':
                parity.extend((b['trace'].reshape(-1,960,19)==row['trace']).all((1,2)))
        data.append(row)
    return {k:np.concatenate([x[k] for x in data]) for k in data[0]},int(sum(parity))


def command_counts(raw,seats):
    # Filter scoped views and life boundaries exactly as in commands(). Keep
    # per-world counts to resample full games instead of individual camera windows.
    t = raw['trace']
    valid = (t[...,12]==4)&(raw['truth'][:,:,0,6]==0)
    parts = []
    for trace,action,ok in zip(t,raw['actions'],valid,strict=True):
        c = camera(None,trace[:,None,7]>0,ok[:,None],trace[:,None,17]>0,action[:,None,:,:2])
        combat = c[c[:,0]==1]
        parts.append(np.r_[combat[:,7:9].sum(0,dtype=np.float64),hist(combat[:,:7]).flatten()])
    return group_seats(np.array(parts),seats)


def command_ci(a,b,reference):
    rng = np.random.default_rng(20261221)
    n = len(a)
    weights = rng.multinomial(n,np.full(n,1/n),size=10000)
    human = hist(reference[reference[:,0]==1,:7])
    def sample(x):
        c = weights@x
        h = c[:,2:].reshape(len(c),*human.shape)
        return np.stack((c[:,0]/c[:,1].clip(min=1e-6),tv(h,human).mean(1)),1)
    bounds = np.quantile(sample(a)-sample(b),[.025,.975],axis=0)
    return dict(boundary_ratio=bounds[:,0].tolist(),command_tv=bounds[:,1].tolist())


def death_context(raw,seats):
    """Partition deaths by observations available during the last eight decisions of that life."""
    t = raw['trace']
    weapons = raw['truth'][:,:,0]
    count = (raw['truth'][:,:,1:,2]>0).sum(-1)
    clock = np.arange(t.shape[1])
    start = np.maximum.accumulate(np.where(t[...,17]>0,clock,0),1)
    def recent(mask):
        last = np.maximum.accumulate(np.where(mask,clock,-99),1)
        return (last>=start)&(last>clock-8)
    sight,group = recent(count>0),recent(count>=2)
    dealt = recent(t[...,8]>0)
    death = t[...,11]
    live = t[...,12]
    partial_life = clock-start<16
    categories = dict(no_view=~sight,single=sight&~group,multiple=group,
                      dealt=dealt,no_damage=~dealt,first_second=partial_life,
                      empty_or_reloading=(weapons[...,1]<=0)|(weapons[...,3]>0))
    out,counts = {},{}
    for key,mask in categories.items():
        k = group_seats((death*mask).sum(1),seats)
        seconds = float((live*mask).sum()/64)
        out[key] = dict(deaths=int(k.sum()),seconds=seconds,per_min=60*k.sum()/max(seconds,.01))
        counts[key] = k
    np.testing.assert_array_equal(counts['no_view']+counts['single']+counts['multiple'],
                                  group_seats(death.sum(1),seats))
    return out,counts


def death_ci(a,b):
    n = len(a['no_view'])
    indices = np.random.default_rng(20261221).integers(n,size=(10000,n))
    return {k:np.quantile((a[k]-b[k])[indices].sum(1),[.025,.975]).tolist() for k in a}


def analyze(root,mode,ref,reference,signatures):
    seats = 1 if mode=='ffa' else 5
    starts = []
    policies,stats,cmd,deaths = {},{},{},{}
    for arm in ARMS:
        raw,parity = matches(root,mode,arm,signatures[arm])
        if starts:
            np.testing.assert_array_equal(raw['initial'],starts[0])
        else:
            assert len(np.unique(raw['initial'],axis=0))==len(raw['initial'])
            starts.append(raw['initial'])
        if seats==5:
            assert not raw['truth'][:,:,1:,5].any(), 'unexpected friendly labels'
        result,counts = score(raw,ref,unscoped=True,seats=seats)
        assert len(counts[1])==len(starts[0])
        result['commands'] = commands(raw,reference,unscoped=True)
        result['death_context'],deaths[arm] = death_context(raw,seats)
        cmd[arm] = command_counts(raw,seats)
        totals = cmd[arm].sum(0)
        np.testing.assert_allclose(totals[0]/totals[1],result['commands']['combat']['boundary_ratio'],rtol=1e-5)
        active = raw['det'][...,2]>0
        seen = raw['trace'][...,7]>0
        result['peak'] = dict(on_pct=100*active.mean(),on_visible_pct=100*active[seen].mean(),
                              on_clear_pct=100*active[~seen].mean(),precision_pct=100*seen[active].mean())
        if mode=='tdm' and arm=='original23':
            result['identical_archived_povs'] = parity
        if mode=='ffa' and arm=='sft10':
            old = json.loads((OLD/'report.json').read_text())['policies']['C_first']
            for field in ('match','camera','combat','commands'):
                assert result[field]==old[field],field
        m = result['match']
        print(mode,arm,int(m['kills']),int(m['deaths']),'kd',round(m['kd'],3),
              'damage/min',round(m['damage_min']),'camera',round(result['camera']['balanced_tv'],3),flush=True)
        policies[arm],stats[arm] = result,counts
        del raw
    paired = {}
    for a,b in [('sft23','original23'),('sft23','sft10'),('sft10','original23')]:
        paired[f'{a}-{b}'] = dict(**intervals(stats[a],stats[b]),**command_ci(cmd[a],cmd[b],reference),
                                  deaths=death_ci(deaths[a],deaths[b]))
    out = dict(worlds=len(starts[0]),seats=seats,seeds=[start(mode,i)[0] for i in range(4)],
               policies=policies,paired_95=paired)
    if mode=='ffa':
        # The old experiment also retained the untreated 10M control on these starts.
        # Estimate how the size of the SFT gain changed, on the same resampled worlds.
        values = []
        for rank in range(4):
            with np.load(OLD/'matches'/f'parent-{rank}.npz') as raw:
                assert raw['seed']==out['seeds'][rank] and raw['controller']=='parent'
                np.testing.assert_array_equal(raw['initial'],np.split(starts[0],4)[rank])
                values.append(raw['trace'][...,10:12].sum(1))
        old = np.concatenate(values)
        n = len(old)
        w = np.vstack((np.ones(n),np.random.default_rng(20261221).multinomial(n,np.full(n,1/n),size=10000)))
        def kd(k,d):
            return (w@k)/(w@d).clip(min=1)
        rates = {k:kd(data[0]['kills'],data[0]['deaths']) for k,data in stats.items()}
        original10 = kd(*old.T)
        effect = (rates['sft23']-rates['original23'])-(rates['sft10']-original10)
        out['gain_comparison'] = dict(original10=original10[0],change=effect[0],
                                      ci95=np.quantile(effect[1:],[.025,.975]).tolist())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ffa-only',action='store_true')
    args = parser.parse_args()
    root = ROOT/'sft730/paired'
    signatures = profile(root)
    ref = np.load(OUT/'camera.npy')
    reference = np.load(OUT/'commands.npy')
    human = {k:camera_summary(ref[ref[:,0]==i]) for i,k in enumerate(('quiet','combat'))}
    human['commands'] = command_summary(reference,np.load(OUT/'speeds.npy'),reference)
    out = dict(human=human,signatures=signatures)
    for arm,source in (('sft10',OLD),('sft23',root)):
        data = json.loads((source/'C.json').read_text())
        data['metrics'] = data['metrics'][:1]
        out.setdefault('training',{})[arm] = data
    for mode in (('ffa',) if args.ffa_only else ('ffa','tdm')):
        out[mode] = analyze(root,mode,ref,reference,signatures)
    path = root/('progress.json' if args.ffa_only else 'report.json')
    path.with_suffix('.tmp').write_text(json.dumps(out,indent=2,allow_nan=False,default=float)+'\n')
    path.with_suffix('.tmp').replace(path)


if __name__=='__main__':
    main()
