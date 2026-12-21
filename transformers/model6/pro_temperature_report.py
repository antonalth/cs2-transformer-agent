"""Paired movement and combat metrics from one-minute Dust II matches."""
import argparse
import json
from pathlib import Path
import numpy as np


def long_stops(still, frames=80):
    """Include the whole stationary bout if its duration reaches five seconds."""
    i = np.arange(still.shape[-1])
    def length(x):
        return i - np.maximum.accumulate(np.where(x, -1, i), axis=-1)
    return still & (length(still) + length(still[..., ::-1])[..., ::-1] - 1 >= frames)


def per_world(t):
    """Keep teammates together. All rates use eligible intervals only."""
    live = t[...,12] > 0
    pair = live[...,1:] & live[...,:-1] & (t[...,1:,17] == 0)
    xy = t[...,:2]
    distance = np.linalg.norm(np.diff(xy, axis=2), axis=-1)
    still = (distance < 1) & pair
    keys = t[...,5:7]
    commanded = (keys[...,:-1,:] != 0).any(-1) & pair
    # Trigger is requested during at least one of the four ticks. The trace
    # does not say whether a bullet left the weapon during that interval.
    trigger = (t[:,:,:-1,18]>0) & pair
    # Match team_env.contacts: one new sighting after a second out of view
    # or the start of a new life. Multiple visible opponents count together.
    seen = (t[...,7]>0) & live
    i = np.arange(seen.shape[-1])
    start = np.maximum.accumulate(np.where(t[...,17],i,0),axis=-1)
    def episodes(mask):
        last = np.maximum.accumulate(np.where(mask,i,-1),axis=-1)
        opened = mask.copy()
        opened[...,1:] &= ((last[...,:-1] < start[...,1:]) |
                           (i[1:] - last[...,:-1] > 16))
        return opened
    openings = episodes(seen)
    dealt = (t[...,8]>0) & live
    exchanges = episodes(dealt | ((t[...,9]>0) & live))
    # Count each exchange with any outgoing damage exactly once per player.
    ids = exchanges.cumsum(-1)
    hits = dealt.copy()
    prior = np.maximum.accumulate(np.where(dealt,ids,0),axis=-1)
    hits[...,1:] &= ids[...,1:] > prior[...,:-1]
    switch = (np.diff(keys, axis=2) != 0).any(-1) & pair
    flip = (switch[...,1:] & switch[...,:-1] &
            (keys[...,2:,:] == keys[...,:-2,:]).all(-1))
    # Use one four-second window per second. Zero displacement windows count.
    windows = np.lib.stride_tricks.sliding_window_view(pair, 64, axis=2)[:,:,::16].all(-1)
    delta = xy[:,:,64::16] - xy[:,:,:-64:16]
    net = np.linalg.norm(delta, axis=-1)
    def count(x):
        return x.sum((1,2), dtype=np.float64)
    return dict(pairs=count(pair), stopped=count(still), long=count(long_stops(still)),
                openings=count(openings), seen=count(seen), live=count(live),
                exchanges=count(exchanges), hits=count(hits),
                trigger=count(trigger), trigger_distance=count(distance*trigger),
                trigger_keys=count(trigger & commanded), trigger_still=count(trigger & still),
                idle=count(pair & ~commanded), active_stopped=count(still & commanded),
                passive_stopped=count(still & ~commanded), switches=count(switch),
                triples=count(pair[...,1:] & pair[...,:-1]), flips=count(flip),
                distance=count(distance*pair), span=count(net*windows), windows=count(windows),
                near=count((net<32)&windows), far=count((net>=128)&windows),
                kills=count(t[...,10]), deaths=count(t[...,11]), damage=count(t[...,8]),
                ticks=count(t[...,12]))


def metrics(counts, ix=slice(None)):
    c = {key:x[ix].sum(-1) for key,x in counts.items()}
    def rate(k, denom='pairs', scale=100):
        return scale*c[k]/np.maximum(c[denom],1)
    return dict(stopped_pct=rate('stopped'), stopped_5s_pct=rate('long'), no_keys_pct=rate('idle'),
                sightings=c['openings'], visible_pct=rate('seen','live'),
                exchanges=c['exchanges'], exchanges_min=rate('exchanges','ticks',3840),
                hit_exchange_pct=rate('hits','exchanges'), damage_exchange=rate('damage','exchanges',1),
                deaths_min=rate('deaths','ticks',3840), kills_min=rate('kills','ticks',3840),
                trigger_keys_pct=rate('trigger_keys','trigger'), trigger_speed=rate('trigger_distance','trigger',16),
                trigger_stopped_pct=rate('trigger_still','trigger'),
                stopped_with_keys_pct=rate('active_stopped'), stopped_no_keys_pct=rate('passive_stopped'),
                speed=rate('distance',scale=16), displacement_4s=rate('span','windows',1),
                under32_4s_pct=rate('near','windows'), at_least128_4s_pct=rate('far','windows'),
                changes_s=rate('switches',scale=16), reversals_s=rate('flips','triples',16),
                kills=c['kills'], deaths=c['deaths'], kd=rate('kills','deaths',1),
                damage_min=rate('damage','ticks',3840))


def load(folder, mode, *, confirm=False):
    blocks = []
    for rank in range(4):
        with np.load(folder/f'{mode}-{rank}.npz', allow_pickle=False) as data:
            blocks.append((data['trace'],data['initial'],int(data['seed'])))
    trace, starts, seeds = zip(*blocks)
    trace = np.concatenate(trace)
    shape = (64 if confirm else 32,1,960,19) if mode=='ffa' else (24,5,960,19)
    if (trace.shape != shape or not np.isfinite(trace).all() or
            not (trace[...,13].sum(2)==1).all() or len(set(seeds))!=4):
        raise ValueError(f'invalid match set in {folder}')
    return trace, np.concatenate(starts), seeds


def paired(x, ref):
    n = len(x['pairs'])
    ix = np.random.default_rng(20261220).integers(n, size=(10000,n))
    a,b = metrics(x,ix),metrics(ref,ix)
    return {key:np.quantile(a[key]-b[key],[.025,.975]).tolist() for key in a}


def key_histogram(trace):
    """Same half-second windows and quarter-second stride as the pro reference."""
    keys = trace[...,5:7]
    valid = (trace[...,12]>0) & (keys<3).all(-1)
    pairs = valid[...,1:] & valid[...,:-1] & (trace[...,1:,17]==0)
    changes = (keys[...,1:,:] != keys[...,:-1,:]).any(-1)
    def chunks(x):
        return np.lib.stride_tricks.sliding_window_view(x,8,axis=-1)[:,:,::4]
    n = chunks(changes)[chunks(pairs).all(-1)].sum(-1)
    if not len(n):
        raise ValueError('no valid half-second windows')
    return np.bincount(n,minlength=9)/len(n)


def active_holds(keys, pair):
    """Lengths of completed non-neutral key combinations, in decisions.

    Both changes bounding a run must be observed in the same life. An invalid
    pair (including the separator between rows) cuts a run on both sides.
    """
    switch = (np.diff(keys, axis=-2) != 0).any(-1) & pair
    active = (keys[..., 1:, :] != 0).any(-1)
    def separate(a):
        return np.concatenate([a,np.zeros_like(a[...,:1])],axis=-1).ravel()
    bounds = np.flatnonzero(~separate(pair & ~switch))
    changed = separate(switch)[bounds]
    keep = changed[:-1] & changed[1:] & separate(active)[bounds[:-1]]
    return np.diff(bounds)[keep]


def sampler_report(ppo, step, mode, confirm=False):
    run = ppo / 'movement' / f'step{step}'
    if confirm:
        run = run/'confirm'
        base,initial,seeds = load(run/'t0.35',mode,confirm=True)
        if mode!='ffa' or seeds!=tuple(20301600+100*i for i in range(4)):
            raise ValueError('unexpected confirmation seeds')
        _,old,old_seeds = load(ppo/'benchmarks'/f'step{step}',mode)
        if set(seeds)&set(old_seeds) or set(map(bytes,initial))&set(map(bytes,old)):
            raise ValueError('reused a regular benchmark start')
    else:
        # A follow-up can evaluate just the selected sampler against the
        # existing production trace. If we redrew the control, verify it below.
        base,initial,seeds = load(ppo/'benchmarks'/f'step{step}',mode)
    def read(folder):
        trace,starts,order = load(folder,mode,confirm=confirm)
        np.testing.assert_array_equal(initial,starts)
        np.testing.assert_array_equal(seeds,order)
        return trace
    cold = per_world(base)
    human = json.loads((ppo.parents[2]/'human.json').read_text())['summary']
    hist = np.array(human['distributions']['key_hist'])
    results = dict(step=step,mode=mode,confirm=confirm,worlds=len(base),seeds=seeds,
                   human={k:human[k] for k in ('changes_s','reversals_s')},arms={})
    labels = {'t0.35':base}
    for folder in sorted([*run.glob('t[0-9]*'), *run.glob('*/t[0-9]*')]):
        if folder.parent==run/'confirm' or not list(folder.glob(f'{mode}-*.npz')):
            continue
        trace = read(folder)
        if folder == run/'t0.35':
            np.testing.assert_array_equal(trace,base)
        labels[str(folder.relative_to(run))] = trace
    if confirm and 't1' not in labels:
        raise ValueError('confirmation requires both independent controls')
    hot = per_world(labels['t1']) if 't1' in labels else None
    for label,trace in labels.items():
        counts = per_world(trace)
        keys = key_histogram(trace)
        live = trace[...,12]>0
        pair = live[...,1:] & live[...,:-1] & (trace[...,1:,17]==0)
        holds = active_holds(trace[...,5:7],pair)
        lengths = np.bincount(np.minimum(holds,9),minlength=10)[1:]
        results['arms'][label] = dict(
            metrics=metrics(counts),key_hist=keys.tolist(),key_tv=float(abs(keys-hist).sum()/2),
            active_hold_counts_1_to_9plus=lengths.tolist(),
            vs_035=paired(counts,cold),vs_100=paired(counts,hot) if hot else None)
    return results


def report(ppo, step, mode):
    run = ppo / 'movement' / f'step{step}'
    standard,initial,seeds = load(ppo/'benchmarks'/f'step{step}',mode)
    def read(folder):
        trace,starts,order = load(folder,mode)
        np.testing.assert_array_equal(initial,starts)
        np.testing.assert_array_equal(seeds,order)
        return trace
    ref = read(run/'t0.35')
    tc = per_world(ref)
    bc = per_world(read(ppo/'benchmarks'/'step0'))
    checkpoint = per_world(standard)
    result = dict(worlds=len(ref), control_exact=bool(np.array_equal(ref,standard)),
                  before_rl=metrics(bc), after_rl=metrics(checkpoint),
                  rl_change_95=paired(checkpoint,bc), temperatures={})
    for folder in sorted(run.glob('t[0-9]*'), key=lambda p:float(p.name[1:])):
        if not folder.is_dir() or len(list(folder.glob(f'{mode}-*.npz')))!=4:
            continue
        x = per_world(read(folder))
        result['temperatures'][folder.name[1:]] = dict(metrics=metrics(x), change_95=paired(x,tc))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ppo', type=Path)
    parser.add_argument('step', type=int)
    parser.add_argument('--modes',nargs='+',choices=['tdm','ffa'],default=['tdm','ffa'])
    parser.add_argument('--samplers',action='store_true')
    parser.add_argument('--confirm',action='store_true')
    args = parser.parse_args()
    for mode in args.modes:
        if args.samplers or args.confirm:
            result = sampler_report(args.ppo,args.step,mode,args.confirm)
            path = args.ppo/'movement'/f'step{args.step}'
            if args.confirm:
                path = path/'confirm'
            (path/f'samplers-{mode}.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
            print(mode, 'matches', result['worlds'], 'human', result['human'])
            for label,row in result['arms'].items():
                print(label, 'key_tv',round(row['key_tv'],3),
                      {k:round(float(v),3) for k,v in row['metrics'].items()})
            continue
        result = report(args.ppo,args.step,mode)
        path = args.ppo/'movement'/f'step{args.step}'/f'{mode}.json'
        path.write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
        print(mode,'identical control',result['control_exact'])
        for temp,row in result['temperatures'].items():
            print(temp,{k:round(float(v),3) for k,v in row['metrics'].items()})
