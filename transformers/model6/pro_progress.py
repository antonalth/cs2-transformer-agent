"""Refresh the comparison of both decoders from completed PPO checkpoints."""
import argparse
import json
from pathlib import Path
import time

from .pro_monitor import paired_matches


SAMPLERS = [('Independent', 'matches', '.'), ('Sticky50', 'sticky50_matches', 'sticky50')]
MODES = dict(ffa='Free-for-all', tdm='Team deathmatch', full='Full 5v5', late='Late 5v5')
TRACK = dict(hit_exchange_pct='Exchanges with damage dealt (pp)', damage_exchange='Damage per exchange',
             exchanges_min='Exchanges per minute', deaths_min='Deaths per minute',
             kills_min='Kills per minute', kd='K/D', stopped_5s_pct='Long stops (pp)',
             displacement_4s='Four-second travel')


def report(files):
    rows = [(p.parent, json.loads(p.read_text())) for p in files]
    rows = sorted(((p,d) for p,d in rows if 'sticky50_matches' in d), key=lambda r:r[1]['step'])
    if not rows:
        raise ValueError('no paired checkpoint yet')
    lines = ['# Sticky50 training on Dust II', '',
             f"Latest paired checkpoint at **{rows[-1][1]['seen']:,}** decisions. "
             f"Sticky50 training started after {rows[0][1]['seen']:,} decisions.", '',
             'Read down each sampler to see how the weights changed. Compare rows at the same '
             'step to see how sampling changed play. Both use identical starts. '
             'Independent uses temperature 0.35. Sticky50 uses 1.00 and a 50% repeat probability per axis.', '',
             'A damage exchange starts after spawn or a second without dealing or taking damage. '
             'The hit column counts exchanges where the player dealt any damage. Rates use active '
             'player time. Long stops count time in pauses lasting at least five seconds. '
             'Travel measures mean four-second displacement in map units within a life.', '']
    for mode,title in MODES.items():
        group = [(p,d) for p,d in rows if mode in d['matches']]
        if not group:
            continue
        start,first = group[0]
        end,last = group[-1]
        n = int(first['matches'][mode]['worlds'])
        lines += [f'## {title} ({n} games per sampler per checkpoint)', '',
                  '| Decisions | Sampler | Kills / deaths | K/D | Exchanges/min | Hit | Damage/exchange | Damage/min | Long stops | Travel |',
                  '|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for path,data in group:
            for name,key,_ in SAMPLERS:
                v = data[key][mode]
                lines.append(f"| [{data['seen']:,}](benchmarks/{path.name}/summary.json) | {name} "
                             f"| {v['kills']:.0f} / {v['deaths']:.0f} | {v['kd']:.3f} "
                             f"| {v['exchanges_min']:.1f} | {v['hit_exchange_pct']:.1f}% "
                             f"| {v['damage_exchange']:.1f} | {v['damage_min']:.0f} "
                             f"| {v['stopped_5s_pct']:.1f}% | {v['displacement_4s']:.0f} |")
        lines.append('')
        if len(group)<2:
            lines += ['The first row pair is the baseline. The next paired checkpoint will show change over time.', '']
            continue
        lines += [f"### Change from {first['seen']:,} to {last['seen']:,} decisions", '',
                  '| Metric | Independent | Sticky50 |', '|---|---:|---:|']
        cells = {key:[] for key in TRACK}
        for _,_,sub in SAMPLERS:
            a,b,ci = paired_matches(start/sub,mode,4,other=end/sub)
            for k in TRACK:
                lo,hi = ci[k]
                cells[k].append(f'{b[k]-a[k]:+.3f} [{lo:+.3f}, {hi:+.3f}]')
        lines.extend(f'| {label} | {cells[k][0]} | {cells[k][1]} |' for k,label in TRACK.items())
        lines.append('')
    lines += ['Brackets give individual 95% intervals over 10,000 paired match resamples. '
              'Teammates stay together. “pp” means percentage points. These intervals describe '
              'match variation for this training run. They cannot isolate the effect of using '
              'Sticky50 during training from the effect of additional PPO updates.', '']
    return '\n'.join(lines)


def combat_report(ppo,files):
    """Keep the unsupervised parent, supervised fork and subsequent PPO separate."""
    rows=sorted(((f.parent,json.loads(f.read_text())) for f in files),key=lambda x:x[1]['step'])
    first,base=rows[0]
    parent=ppo.parent/'ppo'/'benchmarks'/first.name
    raw=json.loads((parent/'summary.json').read_text())
    if base['step']!=913 or raw['counts']!=base['counts'] or base['weights']['combat']['change_norm']!=0:
        raise ValueError('expected the matched pre- and post-SFT step 913 benchmarks')
    lines=['# Mixed PPO on Dust II with the combat head','',
           f"Latest completed benchmark at **{rows[-1][1]['seen']:,} decisions**. "
           "Both step 913 policies share the same 30,051,840 PPO decisions. "
           "C adds 1,024,000 supervised draws from 68,018 bot decisions. "
           "Subsequent rows include mixed PPO updates to C and the rest of the policy.",'',
           "Sticky50 is the training sampler. Each row uses fixed starts in cs2.c. "
           "FFA reports outright first places and TDM reports wins by kills. "
           "The 5v5 rows include clock wins in parentheses. Damage and turns over 20° "
           "per decision are per active player minute. Travel is mean four-second displacement in map units.",'']
    for mode,title in MODES.items():
        group=[(f,d) for f,d in rows if mode in d['matches']]
        last,now=group[-1]
        lines += [f"## {title} ({int(raw['matches'][mode]['worlds'])} games per row)",'',
                  '| Policy | Sampler | Kills / deaths | K/D | Wins | Damage/min | Turns >20°/min | Travel |',
                  '|---|---|---:|---:|---:|---:|---:|---:|']
        for folder,d in [(parent,raw),*group]:
            label='Parent' if folder==parent else 'C' if folder==first else f"{d['seen']/1e6:.2f}M"
            prefix='../ppo/' if folder==parent else ''
            for name,key,_ in reversed(SAMPLERS):
                v=d[key][mode]
                wins=str(int(v['first' if mode=='ffa' else 'wins']))
                if 'clock_wins' in v:
                    wins+=f" ({int(v['clock_wins'])})"
                lines.append(f"| [{label}]({prefix}benchmarks/{folder.name}/summary.json) | {name} "
                             f"| {v['kills']:.0f} / {v['deaths']:.0f} | {v['kd']:.3f} | {wins} "
                             f"| {v['damage_min']:.0f} | {v['snaps_min']:.2f} | {v['displacement_4s']:.0f} |")
        lines.append('')
        for note,start,stop in [('C versus parent',parent,first),
                                (f"Step {now['step']} versus C",first,last)]:
            if start==stop:
                continue
            a,b,ci=paired_matches(start/'sticky50',mode,4,other=stop/'sticky50')
            lo,hi=ci['kd']
            lines.extend([f"{note} with Sticky50 changed K/D by {b['kd']-a['kd']:+.3f} "
                          f"(95% paired interval {lo:+.3f} to {hi:+.3f}).",''])
    lines.extend(['## Retention and parameter changes','',
                  'Changes are relative to the supervised fork. A smaller held-out human action loss is better.','',
                  '| Step | Decisions | Action loss | Planner | Vision | Audio | Executor | Combat |',
                  '|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for _,d in rows:
        parts=' | '.join(f"{d['weights'][k]['relative_pct']:.4f}%" for k in
                         ('planner','vision','audio','executor','combat'))
        lines.append(f"| {d['step']} | {d['seen']:,} | {d['dev']['human_action_loss']:.4f} | {parts} |")
    lines.extend(['','Intervals use 10,000 resamples of matched starts, keeping each team together. '
                  'They capture variation across matches in one training run.',''])
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ppo', type=Path)
    parser.add_argument('--watch',action='store_true')
    parser.add_argument('--combat',action='store_true')
    args = parser.parse_args()
    path = args.ppo/('combat.md' if args.combat else 'sampling.md')
    seen = None
    while True:
        files = sorted((args.ppo/'benchmarks').glob('step*/summary.json'))
        signature = tuple((p,p.stat().st_mtime_ns) for p in files)
        if files and signature!=seen:
            tmp = path.with_suffix('.partial')
            tmp.write_text(combat_report(args.ppo,files) if args.combat else report(files))
            tmp.replace(path)
            print('Updated',path,flush=True)
            seen = signature
        if not args.watch:
            if not files:
                raise ValueError('no completed benchmark yet')
            return
        if files and args.combat:
            latest=max(files,key=lambda p:int(p.parent.name[4:]))
            counts=json.loads(latest.read_text())['counts'][-1]
            if counts['round']>=10000000 and min(counts['tdm'],counts['ffa'])>=5000000:
                return
        time.sleep(20)


if __name__=='__main__':
    main()
