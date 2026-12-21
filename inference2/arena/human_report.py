"""Validate and summarize the four independent human-prior experiments."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from motion_report import audit
from human_motion import client, sim as load_motion
from series_report import summarize, compare, simulated

ARMS = dict(a='existing', b='BC KL', c='trajectory', d='trajectory and BC KL')
CONDITIONS = {'a': (.09,1.25,0.,0.), 'b':(0.,0.,.035,0.), 'c':(0.,0.,0.,.1), 'd':(0.,0.,.035,.1)}


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def training(root, prefix):
    common = None
    ref = {}
    report = {}
    for arm in ARMS:
        run = root/f'{prefix}_{arm}'
        meta = json.loads((run/'run.json').read_text())
        config = tuple(meta[k] for k in ('style_weight','exploration','pro_kl','discriminator'))
        if config!=CONDITIONS[arm] or meta['habits']!=([.03,.23,.14] if arm=='a' else [0.]*3):
            raise ValueError(f'wrong prior in {run.name}')
        rest = {k:v for k,v in meta.items() if k not in (
            'name','style_weight','exploration','pro_kl','discriminator','habits')}
        rest['first_rollout_sha256'] = digest(run/'train001_r0.npz')
        if common is not None and common!=rest:
            raise ValueError('inconsistent starting conditions')
        common = rest
        for key in ('reference','bank'):
            file = run/f'{key}.sha256'
            if file.exists():
                if ref.setdefault(key,file.read_text())!=file.read_text():
                    raise ValueError('inconsistent prior')
        history = [json.loads(s) for s in (run/'train.jsonl').read_text().splitlines()]
        steps = meta['steps']
        if ([r['step'] for r in history]!=list(range(1,steps+1))
                or history[-1]['decisions']!=meta['duration']*16*meta['worlds']*steps):
            raise ValueError('incomplete training')
        row = dict(treatment=ARMS[arm], updates=sum(r['updates'] for r in history),
                   initial_adam=history[0]['optimizer_steps']-history[0]['updates'],
                   epochs_cut_short=sum(r['stopped'] for r in history),
                   rejected=sum(r['rejected'] for r in history),
                   decisions=history[-1]['decisions'],seconds=round(sum(r['elapsed'] for r in history),2),
                   peak_gib=max(r['peak_gib'] for r in history),
                   sha256=digest(run/f'{steps}.pt'),checkpoint=run.name+'/'+str(steps),
                   mean_action_kl=float(np.mean([r['pro_kl'] for r in history])))
        if meta['discriminator']:
            desc = [r['discriminator'] for r in history]
            row.update(pairs=np.sum([v['matched'] for v in desc],axis=0).tolist(),
                       mean_paired_accuracy=float(np.mean([v['paired_accuracy'] for v in desc])))
        report[arm] = row
    if len({r['initial_adam'] for r in report.values()})!=1:
        raise ValueError('inconsistent starting optimizer')
    return dict(common=common,training=report,reference_hashes=ref)


def by_world(media, label):
    """Keep each matched world's numerator and denominator together."""
    seeds = []
    for r in sorted(json.loads((media/f'{label}.json').read_text())['results'],key=lambda x:x['seed']):
        row = load_motion(media/f"{label}-{r['profile']}-{r['seed']}.npz")
        lane = row['lane']
        small = (row['net']>1)&(row['net']<=4)
        numerator = np.bincount(lane[small&row['straight']],minlength=r['worlds'])
        denominator = np.bincount(lane[small],minlength=r['worlds'])
        seeds.append(np.stack([numerator,denominator],1))
    return np.concatenate(seeds)


def direct_interval(base, trial):
    order = np.random.default_rng(135).integers(len(base),size=(10000,len(base)))
    def fraction(x):
        x = x[order].sum(1)
        return x[:,0]/x[:,1]
    return np.quantile(fraction(trial)-fraction(base),[.025,.975]).round(4).tolist()


def unzoomed_slots(counts):
    # client_eval checks the spawn order for every seed. The two first-half
    # client loadouts occupy simulated lanes zero and one in each group.
    hits, total = counts.reshape(-1,4,2)[:,:2].sum((0,1))
    return dict(n=int(total), fraction=float(hits/total))


def camera_check(folder):
    """Compare first-half delivered counts and server angles at the same frequency.

    The first two 150s blocks have no zoom. Sample levels are matched, not
    individual windows, since client and server clocks have different phases.
    """
    def direct(net, length):
        use = (net>1)&(net<=4)
        return dict(n=int(use.sum()), fraction=float((net[use]>.9*length[use]).mean()))
    start = int(re.search(r'\[Arena\] Match \d+ start (\d+) 0',(folder/'server.log').read_text())[1])
    with np.load(folder/'trace.npz') as data:
        frames, events = data['frame_ns'], data['events']
    ix = frames.searchsorted(events['frame'])
    vec = np.zeros((len(frames),2))
    np.add.at(vec, ix, np.stack([events['dx'],events['dy']],1)*.044)
    n = np.bincount(ix,minlength=len(frames))
    idx = np.arange(len(frames)//8*8).reshape(-1,8)
    idx = idx[(n[idx]==4).all(1)&(np.diff(frames[idx],axis=1)<100_000_000).all(1)
              &(frames[idx[:,-1]]/1e6-start<299900)]
    delta = vec[idx]
    commands = direct(np.linalg.norm(delta.sum(1),axis=1),np.linalg.norm(delta,axis=2).sum(1))
    observed = []
    for phase in range(4):
        row = client(folder/'motion.csv',phase)
        mask = row['wall_tick']<19200
        observed.append(direct(row['net'][mask],row['length'][mask]))
    return dict(first_half_sent=commands,first_half_observed_by_phase=observed)


def check_game(folder, match, measured):
    if match['roster']['scoreboardKills']!=match['totals']['K']:
        raise ValueError('scoreboard mismatch')
    match['motion'] = measured['client']
    match['commands'] = audit(folder)
    match['camera_check'] = camera_check(folder)
    match['pose_ticks'] = len((folder/'motion.csv').read_text().splitlines())
    if match['pose_ticks']!=match['totals']['applied']:
        raise ValueError('missing server pose samples')


def final(root, prefix):
    result = training(Path('/out/persistent'),prefix)
    labels = ['human_'+arm for arm in ARMS]
    media = root/'media'
    result['pro'] = json.loads((media/'human_ref.json').read_text())
    baseline = json.loads((media/'human_parent.json').read_text())
    if baseline['checkpoint']!=result['common']['checkpoint']:
        raise ValueError('unknown base checkpoint')
    parent = simulated(baseline,16)
    result['parent_sim'] = compare(parent,parent)
    parent_motion = json.loads((media/'human_parent-motion.json').read_text())
    result['parent_sim']['motion'] = parent_motion['sim']
    result['parent_sim']['unzoomed'] = unzoomed_slots(by_world(media,'human_parent'))
    if (root/'results/human_parent/result.json').exists():
        extra = summarize(root,['human_parent'],16)['human_parent']
        extra.pop('sim')
        check_game(root/'results/human_parent',extra,parent_motion)
        result['parent_cs2'] = extra
    games = summarize(root,labels,16)
    control = by_world(media,labels[0])
    result['runs'] = {}
    for arm,label in zip(ARMS,labels):
        match = games[label]
        sim = match.pop('sim')
        if match['checkpoint']!=result['training'][arm]['checkpoint']:
            raise ValueError('wrong game weights')
        folder = root/'results'/label
        rows = simulated(json.loads((media/f'{label}.json').read_text()),16)
        sim['delta_vs_parent_ci95'] = compare(parent,rows)['paired_kd_delta_ci95']
        sim['delta_vs_A_ci95'] = sim.pop('paired_kd_delta_ci95')
        measured = json.loads((media/f'{label}-motion.json').read_text())
        sim['motion'] = measured['sim']
        counts = by_world(media,label)
        sim['direct_fraction_delta_vs_A_ci95'] = direct_interval(control,counts)
        sim['unzoomed'] = unzoomed_slots(counts)
        check_game(folder,match,measured)
        result['runs'][arm] = dict(sim=sim,cs2=match)
    result['review'] = json.loads((media/'human-review.json').read_text())
    if sorted(result['review']['order'])!=labels:
        raise ValueError('video uses different runs')
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prefix',default='dm135')
    args = parser.parse_args()
    if not args.prefix.isidentifier():
        parser.error('expected training prefix')
    data = final(Path('/'),args.prefix)
    Path('/media/human-report.json').write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')
    for arm,run in data['runs'].items():
        print(arm,run['sim']['kd'],run['cs2']['totals']['K'],run['cs2']['totals']['D'],
              run['cs2']['roster']['place'],run['cs2']['motion']['direct_small_turns'])
