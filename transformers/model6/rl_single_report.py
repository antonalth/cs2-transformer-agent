"""Matched comparisons, contact outcomes and checkpoint checks for Model 6.4."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .rl_coord_report import contacts, ratios
from .rl_suite import digest
from .route_report import deathmatch, SEEDS, WORLDS
from .single import ARMS
from .slow_report import load


def audit(root):
    path = root/'progress.json'
    if not path.exists():
        return {}
    log = json.loads(path.read_text())
    ck = load(root/f"{log[-1]['step']}.pt")
    if ck['history']!=log or any(digest(Path(p))!=sha for p,sha in ck['sources'].items()):
        raise RuntimeError('training sources or progress changed')
    if set(SEEDS)&{r['seed'] for step in log for r in step['rank']}:
        raise RuntimeError('PPO evaluated on training games')
    src = load(root.parent/ck['args']['fit']/(ck['arm']+'.pt'))
    delta = {}
    for part in ('slow.embedding','slow.memory','slow.head','body','action','value'):
        changes = [v-src['net'][k] for k,v in ck['net'].items() if k.startswith(part+'.')]
        delta[part] = float(torch.cat([v.flatten() for v in changes]).norm())
        if not delta[part]>0:
            raise RuntimeError(f'no update to {part}')
    return dict(arm=ck['arm'],sources=ck['sources'],change_l2=delta,
                decisions=log[-1]['decisions'],updates=sum(r['updates'] for r in log),
                replay_max=max(max(r['replay_error']) for r in log),history=log)


def report(args):
    out = Path('/out')
    root = out/args.name
    paths = dict(D=out/'routes01',B=out/'routes01',rank=out/'roam63a',step6=out/'coord63c')
    for folder in dict.fromkeys([out/args.baselines,root]):
        for p in sorted(folder.glob('matches_*')):
            if (p/'progress.json').exists():
                paths[p.name.removeprefix('matches_')] = folder
    def references(key):
        return list(dict.fromkeys(['D','B','rank','step6','flat','human',key.split('_')[0]]))
    scores = deathmatch(root,paths,references)
    if scores['missing']:
        raise RuntimeError(scores['missing'])
    scores.update(ppo=audit(root),offline={a:json.loads((out/args.fit/f'{a}_test.json').read_text()) for a in ARMS})
    if scores['ppo']:
        steps = scores['ppo']['history'][-1]['step']
        arm = scores['ppo']['arm']
        pre,post = out/args.fit/f'{arm}_memory.json',root/f'{steps}_memory.json'
        if pre.exists() and post.exists():
            scores['memory'] = dict(before=json.loads(pre.read_text()),after=json.loads(post.read_text()))
    rng = np.random.default_rng(6250)
    w = rng.multinomial(WORLDS,[1/WORLDS]*WORLDS,size=(10000,len(SEEDS))).reshape(10000,-1)
    w = w/(len(SEEDS)*WORLDS)
    samples,contact = {},{}
    for case,base in paths.items():
        rows = []
        for seed in SEEDS:
            with np.load(base/('matches_'+case)/f'{seed}.npz') as raw:
                rows.append(contacts(raw['records']))
        x = {k:np.concatenate([row[k] for row in rows]).astype(float) for k in rows[0]}
        samples[case] = ratios({k:w@v for k,v in x.items()})
        c = contact[case] = ratios({k:float(v.mean()) for k,v in x.items()})
        m = scores['models'][case]
        print(case,'KD, K/min, cells, reversals, efficiency, direct, sightings/min, P(first, K, D)',
              *[round(v,4) for v in (m['kd'],m['kills_per_min'],m['destinations'],m['reverts_per_s'],
                    m['efficiency'],m['direct'],c['sightings'],c['first_damage'],c['kill'],c['death'])])
    pairs = {}
    for a in paths:
        for b in references(a):
            if a!=b and b in paths:
                pairs[a+' - '+b] = {k:[contact[a][k]-contact[b][k],
                       *np.quantile(samples[a][k]-samples[b][k],[.025,.975]).tolist()] for k in contact[a]}
    scores.update(contact=contact,contact_pairs=pairs)
    (root/'report.json').write_text(json.dumps(scores,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--baselines',default='single64_eval')
    p.add_argument('--fit',default='single64_fit')
    args = p.parse_args()
    if not all(name.isidentifier() for name in vars(args).values()):
        p.error('invalid experiment directory')
    report(args)
