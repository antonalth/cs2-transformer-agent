"""Refuse unpaired simulator comparisons and summarize by match, never by frame."""
from pathlib import Path
import json

import numpy as np

from .rl_squad65_report import match,aggregate,human,result,summarize,compare
from .rl_squad69 import rows
from .squad69_eval import STARTS


def read(paths,starts,ref):
    measurements = []
    deathmatch = []
    control = []
    seconds = []
    for path in paths:
        with np.load(path,allow_pickle=False) as data:
            trace,initial = data['trace'],data['start']
            info = json.loads(str(data['info']))
            key = info['kind'],info['seed']
            np.testing.assert_array_equal(starts.setdefault(key,initial),initial)
            if not np.isfinite(trace).all() or not (trace[...,13].sum(2)==1).all():
                raise RuntimeError(f'bad terminal trajectory {path}')
            measurements.extend(match(z,info['kind']) for z in trace)
            seconds.append(info['seconds'])
            if info['kind']=='dm':
                deathmatch.append(trace)
                if 'angles' in data:
                    control.append(data['angles'])
    motion,games = zip(*measurements)
    stats = dict(performance=result(games),motion=summarize(aggregate(motion),ref),
                 decisions_s=sum(g['seconds']*16 for g in games)/sum(seconds))
    if deathmatch:
        angles = np.concatenate(control) if control else None
        stats['contact'] = contact_stats(np.concatenate(deathmatch),angles)
    return stats,games


def audit():
    sets = {}
    summary = {}
    for split in ('dev','train'):
        human_rows,native = [rows(split,k) for k in ('human','native')]
        series = {r['source'][0] for r in human_rows}
        demos = {r['source'][1] for r in human_rows}
        seeds = {r['source'][0] for r in native}
        sets[split] = series,demos,seeds
        summary[split] = dict(series=len(series),demos=len(demos),seeds=len(seeds),
                              human_clips=len(human_rows),native_clips=len(native),
                              human=sum(int((r['ticks']>0).sum()) for r in human_rows),
                              native=sum(int((r['ticks']>0).sum()) for r in native))
        print(split,summary[split])
    if any(a&b for a,b in zip(sets['dev'],sets['train'])):
        raise RuntimeError('training and held-out examples overlap')
    return summary


def report(args,root):
    data = audit()
    starts = {}
    ref = human(Path('/out/squad65data'))
    base = Path('/out/squad68/confirm')
    results = dict(data=data,human=summarize(ref,ref),arms={})
    games = {}
    schedule = None
    specs = {'dm':STARTS,'late':[681201],'full':[681202]}
    for name in ['joint','half','replay']+args.arms:
        row = {}
        if name in args.arms:
            path = root/name
            for key,stem in [('config','config'),('speed',f'speed{args.steps}'),('probe',f'probe{args.steps}')]:
                row[key] = json.loads((path/(stem+'.json')).read_text())
            row['train'] = json.loads((path/'train.jsonl').read_text().splitlines()[-1])
            if (row['config']['arm']!=name or row['train']['arm']!=name or
                row['config']['steps']!=args.steps or row['train']['step']!=args.steps):
                raise ValueError(f'not a completed fit at the requested step for {name}')
            observed = row['config']['seed'],row['train']['samples']
            if schedule is None:
                schedule = observed
            elif observed!=schedule:
                raise ValueError(f'inconsistent training seed or sample counts for {name}')
            for key in ('profile','tracking'):
                data_file = path/f'{key}{args.steps}.json'
                if data_file.exists():
                    row[key] = json.loads(data_file.read_text())
        for kind,seeds in specs.items():
            files = [path/f'{args.steps}_normal_{kind}_{seed}.npz' if name in args.arms else
                     base/f'{name}_{kind}_{seed}.npz' for seed in seeds]
            entry,g = read(files,starts,ref)
            games[name,kind] = g
            entry['vs_joint'] = compare(g,games['joint',kind])
            row[kind] = entry
            if kind=='dm' and name in args.arms:
                row['interventions'] = {}
                for other in sorted(path.glob(f'{args.steps}_*_dm_{seeds[0]}.npz')):
                    mode = other.stem[len(str(args.steps))+1:].split('_dm_')[0]
                    item,group = read([other],starts,ref)
                    item['vs_normal'] = compare(group,g[:len(group)])
                    row['interventions'][mode] = item
        results['arms'][name] = row
        print(name,row['dm']['performance'],row['dm']['motion']['camera_deg_s'])
    for a,b in [('B','A'),('C','B'),('D','C'),('D','A'),('E','B'),('E','D'),('F','B'),('G','E')]:
        if a in args.arms and b in args.arms:
            results['arms'][a]['vs_'+b] = compare(games[a,'dm'],games[b,'dm'])
    (root/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')


def contact_stats(trace,angles=None):
    # Evaluate interruptions across lives, without counting unseen frames after a death.
    alive = trace[...,12]>0
    visible = alive & (trace[...,7]>0)
    first = visible & (np.pad(~visible[:,:,:-1],((0,0),(0,0),(1,0)),constant_values=True)
                       | (trace[...,17]>0))
    clean = alive[:,:,1:] & alive[:,:,:-1] & (trace[:,:,1:,17]==0)
    motion = np.linalg.norm((np.diff(trace[...,3:5],axis=2)+180)%360-180,axis=-1)
    def rate(mask):
        return float(16*motion[mask&clean].mean()) if (mask&clean).any() else 0.
    onset = first & (trace[...,17]==0)
    stats = dict(visible_pct=100*visible.sum()/alive.sum(),acquisitions=int(first.sum()),
                 visible_turn=rate(visible[:,:,:-1]),other_turn=rate(~visible[:,:,:-1]),
                 first_turn=rate(first[:,:,:-1]),nonspawn_turn=rate(onset[:,:,:-1]),
                 damage_decisions=int((trace[...,8]>0).sum()),quiet_pct=100*(motion[clean]<.25).mean())
    if angles is not None:
        # Use the same nonterminal intervals for commands and realized motion.
        commands = np.linalg.norm(angles[:,:,:-1],axis=-1)
        if commands.shape!=(*clean.shape,2) or not np.isfinite(commands).all():
            raise RuntimeError('invalid logged command geometry')
        for i,k in enumerate(('requested','decoded')):
            stats[k] = float(16*commands[...,i][clean].mean())
            stats[k+'_visible'] = float(16*commands[...,i][clean & visible[:,:,:-1]].mean())
    return stats


def screen(args,root):
    audit()
    starts = {}
    base = Path('/out/squad68/confirm')
    for name in ['joint','half','replay']+args.arms:
        file = (root/name/f'{args.steps}_normal_dm_681200.npz' if name in args.arms
                else base/f'{name}_dm_681200.npz')
        if not file.exists():
            continue
        with np.load(file) as z:
            trace = z['trace']
            np.testing.assert_array_equal(starts.setdefault('dm',z['start']),z['start'])
        print(name,int(trace[...,10].sum()),int(trace[...,11].sum()),
              {k:round(float(v),3) for k,v in contact_stats(trace).items()})


if __name__=='__main__':
    import argparse
    from .rl_squad69_data import ROOT
    from .squad69 import ARMS,EXTRA
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--screen',action='store_true')
    parser.add_argument('--steps',type=int,default=2000,help='final training step of the compared fits')
    parser.add_argument('--arms',nargs='+',choices=ARMS+EXTRA,default=list(ARMS+EXTRA))
    args = parser.parse_args()
    if not args.name.isidentifier():
        parser.error('expected a simple run name')
    (screen if args.screen else report)(args,ROOT/args.name)
