"""Audit matching and calculate world-paired uncertainty for overnight studies."""
import argparse
import json
from pathlib import Path
import numpy as np
from .rl_squad65_report import match,aggregate,result,summarize,motion
from .squad69_report import contact_stats

ROOT = Path('/out/squad7/study19')


def inventory():
    import torch
    from .team_study import CACHE,SPLITS
    import json
    import math
    import hashlib
    series,seen,starts = set(),set(),set()
    result = {}
    with (ROOT/'sample.jsonl').open('w') as stream:
        for split,sizes in SPLITS.items():
            groups,ids = set(),set()
            h,b = 0,0
            for i in range(math.prod(sizes)):
                a = torch.load(CACHE/f'{split}{i}.pt',map_location='cpu',mmap=True,weights_only=True)
                groups.add(a['series'])
                ids.add(a['sha'])
                start = a['sha'],a['frame'],tuple(a['seats'])
                assert start not in starts and a['seed'] not in seen
                starts.add(start)
                seen.add(a['seed'])
                human = int((a['human']['ticks']>0).sum())
                bot = int((a['native']['ticks']>0).sum())
                h += human
                b += bot
                stream.write(json.dumps(dict(split=split,i=i,human=human,bot=bot,**{
                    k:a[k] for k in ('sha','frame','series','seats','seed')}))+'\n')
            assert not series & groups and len(ids)==sizes[0]
            series |= groups
            result[split] = dict(series=len(groups),demos=len(ids),pairs=math.prod(sizes),human=h,bot=b)
    result['fingerprint'] = hashlib.sha256((ROOT/'sample.jsonl').read_bytes()).hexdigest()
    (ROOT/'inventory.json').write_text(json.dumps(result,indent=2))
    print(result)


def reference():
    import torch
    import math
    from .team_study import CACHE,SPLITS
    rows = []
    for i in range(math.prod(SPLITS['test'])):
        pair = torch.load(CACHE/f'test{i}.pt',map_location='cpu',mmap=True,weights_only=True)
        h = pair['human']
        t = h['live'].size(1)
        # A four-second displacement needs 65 positions. Use the extra target
        # only when alive in the same clip, without inventing a final action.
        pose = h['pose'][:,:t+1].numpy()
        alive = pose[...,7]>0
        np.testing.assert_array_equal(alive[:,:t],h['live'].numpy())
        valid = np.pad(h['ticks'].numpy()>0,((0,0),(0,1)))
        keys = np.pad(h['action'][:,:,0,2:4].numpy(),((0,0),(0,1),(0,0)))
        rows.append(motion(pose[...,:5],keys,alive,np.zeros_like(alive),valid))
    data = aggregate(rows)
    output = dict(summary=summarize(data,data),counts={k:v.tolist() for k,v in data.items()})
    (ROOT/'human.json').write_text(json.dumps(output,indent=2,allow_nan=False))
    print({k:v for k,v in output['summary'].items() if k!='distributions'})


def stats(folder,step,kind,mode,blocks,initial,human):
    worlds,motion,times,contacts,totals = [],[],[],[],[]
    for block in blocks:
        path = folder/f'{kind}-{step}-{mode}-{block}.npz'
        with np.load(path,allow_pickle=False) as data:
            info = json.loads(str(data['info']))
            starts = data['initial']
            np.testing.assert_array_equal(initial.setdefault(block,starts),starts)
            tr = data['trace']
            assert info['seed']==19380000+block*100 and info['kind']==kind
            assert np.isfinite(tr).all() and (tr[...,13].sum(2)==1).all()
            assert kind!='dm' or tr.shape[2]==960
            assert kind=='dm' or (np.abs(tr[...,14].sum(2))==1).all()
            for row in tr:
                m,w = match(row,kind)
                motion.append(m)
                worlds.append(w)
            times.append([info['decisions'],info['seconds']])
            c = contact_stats(tr)
            contacts.append(c)
            totals.append(c['acquisitions'])
    m = aggregate(motion)
    motion = summarize(m,m if human is None else human)
    out = result(worlds)
    out.update({k:motion[k] for k in ('stopped_pct','camera_deg_s','snaps_min','reversals_s',
                'speed','path_efficiency','cells_4s','retrace_pct','changes_s','camera_step_change')})
    if human is not None:
        out.update({k:motion[k] for k in ('camera_tv','distance_tv','key_tv','cluster_pct','nearest')})
    out['rate'] = float(np.divide(*np.sum(times,axis=0)))
    for key in ('first_turn','visible_turn','visible_pct','quiet_pct'):
        out[key] = float(np.average([c[key] for c in contacts],weights=totals if key=='first_turn' and sum(totals) else None))
    counts = [[w[q] for q in ('kills','deaths','damage','seconds','win')] for w in worlds]
    return out,counts


def paired(a,b):
    # Each training seed reuses the same block of world starts. Resample those
    # starts together across all seeds and both arms.
    rng = np.random.default_rng(20261219)
    lhs = rhs = 0.
    ix = rng.integers(len(a[0]),size=(10000,len(a[0])))
    for x,y in zip(a,b,strict=True):
        assert len(x)==len(y)==len(a[0])
        lhs = lhs + np.asarray(x)[ix].sum(1)
        rhs = rhs + np.asarray(y)[ix].sum(1)
    def rates(x):
        k,d,dam,t,win = x.T
        return np.stack((k/d.clip(min=1),k*60/t.clip(min=1),dam*60/t.clip(min=1)),1)
    return dict(zip(('kd','kpm','damage_min'),np.quantile(rates(lhs)-rates(rhs),[.025,.975],axis=0).T.tolist()))


def report(args):
    groups = []
    starts = {}
    human = None
    if args.split=='test':
        human = {k:np.asarray(v) for k,v in json.loads((ROOT/'human.json').read_text())['counts'].items()}
    for name in args.names:
        root = ROOT/name
        rows = {}
        for tag in args.arms:
            f = root/tag
            events = [json.loads(e) for e in (f/'events.jsonl').read_text().splitlines()]
            train = [e['ms'] for e in events if e['event']=='fit' and 50<=e['step']<=args.steps]
            replays = {e['mode']:e for e in events if e['event']==args.split and e['step']==args.steps}
            for mode in args.modes:
                metrics,counts = stats(f,args.steps,args.kind,mode,args.blocks,starts,human)
                rows[tag+'-'+mode] = dict(closed=metrics,counts=counts,replay=replays,
                                          ms=float(np.median(train)) if train else None)
        groups.append(rows)
    out = dict(settings=vars(args),results={},intervals={},worlds={})
    keys = list(groups[0])
    for key in keys:
        series = [r[key] for r in groups]
        worlds = out['worlds'][key] = [g['counts'] for g in series]
        k,d,damage,t,wins = np.concatenate(worlds).sum(0)
        mean = {k:float(np.mean([g['closed'][k] for g in series])) for k in series[0]['closed'] if k!='sides'}
        mean.update(kills=int(k),deaths=int(d),kd=k/max(d,1),kpm=k*60/max(t,1),damage_min=damage*60/max(t,1),
                    wins=int(wins),worlds=sum(map(len,worlds)),player_minutes=t/60)
        for field in ('clock_wins','active_seats','seats_with_sighting','kills_short','seconds_short'):
            mean[field] = sum(g['closed'][field] for g in series)
        mean['dpm'] = d*60/max(t,1)
        if all(g['ms'] for g in series):
            mean['train_ms'] = float(np.mean([g['ms'] for g in series]))
        replay = {}
        for m,v in series[0]['replay'].items():
            if all(m in g['replay'] for g in series):
                replay[m] = {k:float(np.mean([g['replay'][m][k] for g in series])) for k in v
                             if k.startswith(('bot_','human_'))}
        out['results'][key] = dict(closed=mean,replay=replay,
                                   by_seed=[g['closed'] for g in series])
        print(key, int(k),int(d),*[round(mean[k],3) for k in ('kd','damage_min','snaps_min','reversals_s',
              'path_efficiency','cells_4s','stopped_pct','first_turn','rate')],
              *[round(replay.get('normal',{}).get(k,-1),4) for k in ('human_move','human_angle','bot_hit8','bot_angle')])
    for key in keys:
        arm,mode = key.split('-')
        for ref in dict.fromkeys((keys[0],args.arms[0]+'-'+mode,arm+'-'+args.modes[0])):
            if ref!=key:
                out['intervals'][key+' vs '+ref] = paired(out['worlds'][key],out['worlds'][ref])
    (ROOT/f'{args.report}.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    return out


def training_status(final=False):
    """Audit the resume payload and pair milestone results on identical starts."""
    import torch
    import contextlib
    import io
    tag = 'null_xy_deep'
    folder = ROOT/'committed'/tag
    state = torch.load(folder/'latest.pt',weights_only=True,map_location='cpu',mmap=True)
    cfg,step = state['config'],state['step']
    assert cfg['tag']==tag and not cfg['smoke'] and len(state['random'])==4
    assert state['optimizer']['state'] and all(torch.isfinite(p).all() for p in state['net'].values())
    events = [json.loads(e) for e in (folder/'events.jsonl').read_text().splitlines()]
    fits = [e for e in events if e['event']=='full_fit' and e['step']<=step]
    starts = [e for e in events if e['event']=='full_start']
    assert all(e['config']==cfg for e in starts)
    assert fits[-1]['step']==step and fits[-1]['seen']==state['seen']
    metadata = dict(step=step,seen=state['seen'],first=starts[0]['timestamp'],last=fits[-1]['timestamp'],
                    params=starts[0]['params'],config=cfg,optimizer_states=len(state['optimizer']['state']),
                    resumed=[e['first'] for e in starts],sampled_maps=sorted({e['map'] for e in fits}))
    if final:
        snapshot = torch.load(folder/f'step{step}.pt',weights_only=True,map_location='cpu',mmap=True)
        assert snapshot['step']==step and snapshot['seen']==state['seen'] and snapshot['config']==cfg
        assert snapshot['net'].keys()==state['net'].keys()
        assert all(torch.equal(t,state['net'][k]) for k,t in snapshot['net'].items())
        metadata['snapshot_matches'] = True
        del snapshot
    del state
    comparisons = {}
    def compare(kind,blocks,arms,split):
        initial = {}
        data = {}
        for label,(name,arm,i) in arms.items():
            path = ROOT/name/arm
            opts = argparse.Namespace(report=label,names=[name],arms=[arm],steps=i,split=split,
                                      kind=kind,modes=['cool'],blocks=list(blocks))
            with contextlib.redirect_stdout(io.StringIO()):
                record = report(opts)
            for block in blocks:
                with np.load(path/f'{kind}-{i}-cool-{block}.npz',allow_pickle=False) as pack:
                    x = pack['initial']
                    np.testing.assert_array_equal(initial.setdefault(block,x),x)
            data[label] = record['worlds'][arm+'-cool']
        keys = list(data)
        for i,k in enumerate(keys):
            for ref in keys[:i]:
                comparisons[k+' vs '+ref] = paired(data[k],data[ref])
    seq = {f'mile{i}':('committed',tag,i) for i in [2000,6000,12000,20000,32000]
           if (folder/f'dm-{i}-cool-108.npz').exists()}
    if seq:
        compare('dm',range(105,109),seq,'dev')
    if final:
        for kind,n in [('dm',8),('full',4),('late',4)]:
            runs = {'old_'+kind:('screen','archive',4096)}
            if kind=='dm':
                for i in (2000,6000,12000):
                    if all((folder/f'dm-{i}-cool-{block}.npz').exists() for block in range(111,119)):
                        runs[f'test{i}'] = ('committed',tag,i)
            runs['trained_'+kind] = ('committed',tag,step)
            compare(kind,range(111,111+n),runs,'test')
    result = dict(training=metadata,intervals=comparisons)
    (ROOT/'comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(result))


if __name__=='__main__':
    import sys
    if len(sys.argv)==3 and sys.argv[1]=='mixture':
        from .team_study_mixture import audit
        audit(int(sys.argv[2]))
        raise SystemExit
    if len(sys.argv)==2 and sys.argv[1] in ('status','final'):
        training_status(sys.argv[1]=='final')
        raise SystemExit
    if sys.argv[1:]==['human']:
        reference()
        raise SystemExit
    if sys.argv[1:]==['inventory']:
        inventory()
        raise SystemExit
    p = argparse.ArgumentParser()
    p.add_argument('report')
    p.add_argument('--names',nargs='+',required=True)
    p.add_argument('--arms',nargs='+',required=True)
    p.add_argument('--steps',type=int,default=3072)
    p.add_argument('--kind',default='dm')
    p.add_argument('--split',default='dev')
    p.add_argument('--modes',nargs='+',default=['cool'])
    p.add_argument('--blocks',nargs='+',type=int,default=[101,102,103])
    a = p.parse_args()
    assert all(s.isidentifier() for s in [a.report,*a.names,*a.arms,*a.modes,a.kind])
    report(a)
