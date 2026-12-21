"""Verify and compare the completed 6.7 evaluations, paired by world across stages."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .rl_squad65_report import KINDS, aggregate, compare, match, motion, result, summarize
from .rl_squad67 import SOURCE
from .rl_squad67_index import ROOT
from .slow_report import load
from .squad67 import TeamPolicy
from .squad67_data import Reader, WORLD, order


@torch.no_grad()
def camera_probe(root):
    """Compare raw predicted camera displacement on exactly the same human histories."""
    rows = json.loads((ROOT/'index.json').read_text())['items']
    plan = order([r for r in rows if r['split']=='dev'],6713,10)
    models = {'initial':TeamPolicy(load(SOURCE)['net']).eval()}
    for name in ('wave0','wave1','wave4','wave8','rl_tdm','rl_final'):
        path = root/(name+'.pt')
        if path.exists():
            net = TeamPolicy().eval()
            net.load_state_dict(load(path)['net'])
            models[name] = net
    reader = Reader()
    totals = {name:np.zeros(4) for name in models}
    for group in plan:
        for i in range(0,len(group),4):
            x,_,a,mask,live = reader.batch(group[i:i+4],pin=False)
            goal = a[mask][...,:2].sum(-2)
            for name,net in models.items():
                pred = net(x,live)[0][mask][...,:2].sum(-2)
                totals[name] += [len(goal),goal.norm(dim=-1).sum().item(),pred.norm(dim=-1).sum().item(),
                                 (pred-goal).norm(dim=-1).sum().item()]
    out = {}
    for name,(n,human,pred,error) in totals.items():
        out[name] = dict(labels=int(n),target_deg_s=16*human/n,raw_deg_s=16*pred/n,error_deg=error/n)
        print(f'{name:9} predicted {16*pred/n:.2f} vs human {16*human/n:.2f} degrees/s, error {error/n:.3f} degrees')
    return out


def human_motion():
    reader = Reader()
    stats = []
    for row in json.loads((ROOT/'index.json').read_text())['items']:
        if row['map']!='de_dust2' or row['split']!='dev':
            continue
        for clip in row['clips']:
            length = clip[1]-clip[0]
            if length<65:
                continue
            _,pose,action,valid,live = reader.batch([(row['sha'],clip)],pin=False)
            alive = live[0,:,:length].numpy()
            stats.append(motion(pose[0,:,:length,:5].numpy(),action[0,:,:length,0,2:4].numpy(),
                                alive,np.zeros_like(alive),valid[0,:,:length].numpy()))
    return aggregate(stats)


def measure(root,stage,kind,logged,starts):
    rows = []
    for rank in range(WORLD):
        path = root/f'{stage}_{kind}_{rank}.npz'
        with np.load(path,allow_pickle=False) as data:
            seed = int(data['seed'])
            if seed!=679000+rank*10+KINDS.index(kind):
                raise ValueError(f'unexpected seed in {path}')
            np.testing.assert_array_equal(starts.setdefault(seed,data['start']),data['start'])
            trace = data['trace']
        if (trace.shape[:2]!=(logged['worlds']//WORLD,5) or not np.isfinite(trace).all() or
                not (trace[...,13].sum(2)==1).all()):
            raise ValueError(f'incomplete evaluation in {path}')
        rows.extend(match(world,kind) for world in trace)
    stats,games = zip(*rows)
    score = result(games)
    if any(score[k]!=logged[k] for k in ('kills','deaths','wins','worlds')):
        raise ValueError(f'inconsistent {stage} {kind} evaluation')
    return score,aggregate(stats),games


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name',nargs='?',default='squad67night')
    args = parser.parse_args()
    if not args.name.isidentifier():
        parser.error('invalid run')
    root = Path('/out')/args.name
    events = [json.loads(line) for line in (root/'events.jsonl').read_text().splitlines()]
    evals = {(r['stage'],r['kind']):r for r in events if r['event']=='eval'}
    ref = human_motion()
    report = dict(supervised=[r for r in events if r['event']=='bc_done'],
                  human_dust2_dev=summarize(ref,ref),camera_probe=camera_probe(root),evaluations={})
    starts = {}
    for kind in KINDS:
        pairs = {}
        for stage in ('bc','tdm','final'):
            if (stage,kind) not in evals:
                continue
            score,stats,games = measure(root,stage,kind,evals[stage,kind],starts)
            m = summarize(stats,ref)
            report['evaluations'][f'{stage}_{kind}'] = dict(
                score=score,motion=m,paired_95={k:compare(games,v) for k,v in pairs.items()})
            pairs[stage] = games
            print(f"{kind:4} {stage:5} {score['kills']}/{score['deaths']} "
                  f"K/D {score['kd']:.3f} wins {score['wins']}/{score['worlds']} "
                  f"clock {score['clock_wins']} seats with sighting {score['seats_with_sighting']} "
                  f"cells/4s {m['cells_4s']:.2f} stopped {m['stopped_pct']:.1f}% "
                  f"camera {m['camera_deg_s']:.1f} degrees/s")
    target = root/'results.json'
    tmp = target.with_suffix('.partial')
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    tmp.replace(target)


if __name__=='__main__':
    main()
