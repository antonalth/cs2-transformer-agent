"""Paired cs2.c results on the 6.5 seeds, with existing reference traces."""
import argparse
import json
from pathlib import Path

import numpy as np

from .rl_squad65_report import KINDS, aggregate, compare, human, match, result, summarize
from .squad66 import ARMS

REF = {
    '6.4': ('squad65fit/solo_base','reference'),
    '6.5 solo': ('squad65retain/solo_rich','bc'),
    '6.5 team base': ('squad65retain/team_base','bc'),
    '6.5 team rich': ('squad65retain/team_rich','bc'),
}


def benchmark(root,ref,labels,controls=False):
    variants = {k:(Path('/out')/run,label) for k,(run,label) in REF.items()}
    for label in labels:
        variants.update({f'{label} {arm}': (root/arm,label) for arm in ARMS})
    if controls:
        for mode in ('ppo_alone','ppo_rolling'):
            variants.update({f'{mode} {arm}': (root/arm,mode) for arm in ('joint','forecast')})
    scores = {}
    for i,kind in enumerate(KINDS):
        seed = 650101+i
        start = None
        games = {}
        scores[kind] = slate = {}
        for key,(run,tag) in variants.items():
            path = run/f'{tag}_{kind}_{seed}.npz'
            with np.load(path,allow_pickle=False) as trace:
                if start is None:
                    start = trace['start']
                np.testing.assert_array_equal(trace['start'],start,err_msg=str(path))
                data = trace['trace']
                info = json.loads(str(trace['info']))
            if (info['seed']!=seed or info['kind']!=kind or info['worlds']!=20 or
                    data.shape[:2]!=(20,5) or not np.isfinite(data).all() or
                    not np.all(data[...,13].sum(2)==1)):
                raise ValueError(f'bad trace {path}')
            motion,worlds = zip(*(match(w,kind) for w in data))
            score = result(worlds)
            assert (score['kills'],score['deaths'])==(info['kills'],info['deaths'])
            games[key] = worlds
            m = summarize(aggregate(motion),ref)
            slate[key] = dict(score=score,motion=m,info=info,source=str(path),games=worlds)
            print(f"{kind:4} {key:22} {score['kills']:3}/{score['deaths']:3} "
                  f"K/D {score['kd']:.3f} W {score['wins']:2} clock {score['clock_wins']:2} "
                  f"reversals {m['reversals_s']:.2f} camera {m['camera_deg_s']:.1f} "
                  f"cells {m['cells_4s']:.2f} stopped {m['stopped_pct']:.1f}%")
        for key in games:
            refs = set(REF)
            if key not in REF:
                stage,arm = key.split()
                refs.add(stage+' individual')
                refs.update(k for k in games if k.endswith(' '+arm))
            slate[key]['paired_95'] = {other:compare(games[key],games[other])
                                       for other in sorted((refs & games.keys())-{key})}
    return scores


def routes(root):
    """Paired intervals over held-out series after averaging replicates."""
    data = {}
    series = None
    for path in sorted(root.glob('route_*.json')):
        raw = json.loads(path.read_text())
        if series is None:
            series = raw['series']
        if series!=raw['series']:
            raise ValueError('route data mismatch')
        data[path.stem[6:]] = raw['rows']
    if not data:
        return {}
    _,ids = np.unique(series,return_inverse=True)
    sample = np.random.default_rng(66).integers(ids.max()+1,size=(5000,ids.max()+1))
    out,boot = {},{}
    for key,rows in data.items():
        stats = np.mean([r['by_clip'] for r in rows],axis=0)
        grouped = np.zeros((ids.max()+1,*stats.shape[1:]))
        np.add.at(grouped,ids,stats)
        by = grouped[sample].sum(1)
        boot[key] = by[:,1]/by[:,0]
        n,d,still,angle,fixed = grouped.sum(0)
        out[key] = dict(horizons=rows[0]['horizons'],count=n.tolist(),
                        horizontal=(d/n).tolist(),stationary=(still/n).tolist(),
                        angle=(angle/n).tolist(),fixed_angle=(fixed/n).tolist(),
                        seconds=[r['seconds'] for r in rows],seeds=[r['seed'] for r in rows])
    for key in out:
        out[key]['vs_split_95'] = np.percentile(boot[key]-boot['split'],[2.5,97.5],axis=0).T.tolist()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--controls',action='store_true')
    parser.add_argument('--labels',nargs='+',choices=['bc','bc_alone','ppo','ppo_alone'],default=['bc'])
    args = parser.parse_args()
    if not args.name.isidentifier():
        parser.error('invalid run')
    root = Path('/out')/args.name
    ref = human(Path('/out/squad65data'))
    scores = benchmark(root,ref,args.labels,args.controls)
    extra = {}
    for arm in ARMS:
        extra[arm] = {p.stem:json.loads(p.read_text()) for p in (root/arm).glob('*.json')
                      if p.stem in ('fit','test','ppo','bc_probe','ppo_probe')}
    vision = [json.loads(p.read_text()) for p in sorted(root.glob('vision?.json'))]
    report = dict(labels=args.labels,matched_starts=True,human=summarize(ref,ref),
                  results=scores,diagnostics=extra,vision=vision,routes=routes(root))
    (root/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
