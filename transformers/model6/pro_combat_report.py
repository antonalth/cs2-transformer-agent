"""Analyse paired decisions on each driver's exact frames, plus whole-match outcomes."""
import argparse
import json
from pathlib import Path

import numpy as np

from .pro_temperature_report import metrics, paired, per_world


def load(root,arm):
    rows = []
    matches = []
    for rank in range(4):
        with np.load(root/f'{arm}-{rank}.npz') as raw:
            other = {'bot_bc':'ffa69_images/10000','bot_success':'ffa70_v1h4w400/1600','gain':'gain'}
            assert raw['seed']==696003+10*rank and str(raw['old'])==other.get(arm,'dm112_habits/40')
            rows.append({k:raw[k] for k in ('trace','truth','after','targets','actions')})
            base = root.parents[1]/'benchmarks'/root.name
            if arm=='sticky50':
                base = base/'sticky50'
            with np.load(base/f'ffa-{rank}.npz') as reference:
                np.testing.assert_array_equal(raw['initial'],reference['initial'])
                if arm in ('independent','sticky50'):
                    matches.append(np.array_equal(raw['trace'],reference['trace'][:,0]))
    return {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}, matches


def pct(values):
    return float(100*values.mean()) if values.size else None


def examine(data,arm):
    t = data['trace']
    if t.shape!=(32,960,19):
        raise ValueError(f'unexpected match batch {t.shape}')
    world = per_world(t[:,None])
    result = metrics(world)
    objects = data['truth'][:,:,1:]
    weapon = data['truth'][:,:,0]
    after = data['after']
    seen = objects[...,2]>0
    count = seen.sum(-1)
    one = count==1
    # The observer stored yaw_target - yaw_view. Positive game delta_yaw SUBTRACTS
    # from view yaw. convert_control also negates vertical input before application.
    offset = objects[...,3:5]*[-1,1]
    err = np.linalg.norm(offset,axis=-1)
    selected = np.where(seen,err,np.inf).argmin(-1)
    idx = np.indices(count.shape)
    at = (*idx,selected)
    eye = objects[at]
    goal = offset[at]
    angle = err[at]
    actions = data['actions']
    xy = actions[...,:2].sum(-2)
    trigger = actions[...,9].max(-1)>0
    moved = np.linalg.norm(goal[...,None,:]-xy,axis=-1)
    closer = angle[...,None]-moved
    peak = data['targets'].reshape(*count.shape,2,3)
    distance = np.linalg.norm(eye[...,None,:2]-peak[...,:2],axis=-1)
    # Independent score scales. Compare location alone and detection at equal
    # empirical false-positive rates on frames without an in-view eye.
    threshold = np.quantile(peak[count==0,:,2],.99,axis=0,method='higher')
    locked = (distance<=8)&(peak[...,2]>threshold)
    ready = (weapon[...,1]>0)&(weapon[...,2]<=0)&(weapon[...,3]<=0)
    actual = (weapon[...,0]==after[...,0])&(weapon[...,1]>after[...,1])
    live = t[...,12]>0
    visible = count>0
    fresh = t[...,17]>0
    clock = np.arange(t.shape[1])
    last = np.maximum.accumulate(np.where(visible,clock,-100),axis=1)
    start = visible & (fresh | (clock-np.roll(last,1,axis=1)>16))
    start[:,0] = visible[:,0]
    far = one & (angle>=5)&(angle<30)
    aligned = one & (angle<=2)
    # Validate units, action ordering, observer timing and axis signs from actual turns.
    executed = int(arm in ('old','mouse','both','bot_bc','bot_success','gain'))
    keys_driver = int(arm in ('old','keys'))
    trigger_driver = int(arm in ('old','fire','both','bot_bc','bot_success'))
    np.testing.assert_array_equal(t[...,5:7][live],actions[:,:,keys_driver,0,2:4][live])
    np.testing.assert_array_equal(t[...,18][live]>0,trigger[...,trigger_driver][live])
    expected = xy[:,:-1,executed,:]
    diff = np.diff(t[...,3:5],axis=1)
    valid = ~fresh[:,1:] & (t[:,:-1,12]==4) & (np.abs(t[:,1:,4])<88)
    discrepancy = np.abs((expected+diff+180)%360-180)[valid]
    result.update(frames=int(live.sum()),visible=int(visible.sum()),solo=int(one.sum()),
                  detector_fpr_at_zero=pct(peak[~visible,0,2]>0),
                  detector_active=pct(peak[...,0,2]>0),
                  shots=int(actual.sum()),firing_pct=pct(t[...,18]>0),
                  seen_fire_pct=pct(t[visible,18]>0),empty_fire_pct=pct(t[~visible,18]>0),
                  centered_pct=pct(angle[one]<=2),turn_p99=float(np.quantile(discrepancy,.99)),
                  near_ready_shot_pct=pct(actual[aligned&ready]),far_ready_shot_pct=pct(actual[far&ready]),
                  near_ready_moving_pct=pct(weapon[aligned&ready,7]>100),
                  damage_shot=float(t[...,8].sum()/max(1,actual.sum())))
    if result['turn_p99']>.01:
        raise ValueError(f'camera calibration check failed {result["turn_p99"]}')
    # All start frames have eight subsequent observations available. Loss of
    # sight, another life or a target respawn cannot count as acquisition.
    encounters = {}
    for name,mask in [('all',one),('5-30',far),('center',aligned)]:
        w,f = np.where(start&mask&(clock<t.shape[1]-8))
        k = selected[w,f]
        first = objects[w,f,k,7]
        ix = (w[:,None],f[:,None]+np.arange(9))
        goal_ix = (*ix,k[:,None])
        same = (objects[goal_ix][...,7]==first[:,None]) & seen[goal_ix]
        alive = np.cumsum(fresh[ix][:,1:],axis=-1)==0
        same[:,1:] &= alive
        centered = (err[goal_ix]<=2)&same
        life = np.ones_like(same)
        life[:,1:] = alive
        hits = (t[ix][...,8]>0)&life
        shots = actual[ix]&life
        summary = dict(n=len(w),in_range_250=pct(centered[:,:5].any(1)),
                       in_range_500=pct(centered.any(1)),shot_500=pct(shots[:,:8].any(1)),
                       damage_500=pct(hits[:,:8].any(1)),death_500=pct(((t[ix][...,11]>0)&life)[:,:8].any(1)))
        encounters[name] = summary
    groups = {}
    last_delta = -np.diff(t[...,3:5],axis=1,prepend=t[:,:1,3:5])
    last_delta = (last_delta+180)%360-180
    last_turn = np.linalg.norm(last_delta,axis=-1)
    against = (last_delta*goal).sum(-1)<0
    reverse = far&~fresh&against&(last_turn>=.5)
    # Undo view rotation and track the same seat through the previous frame.
    # This is relative bearing change, including the observer's translation.
    prev = (idx[0],idx[1]-1,selected)
    consecutive = far&~fresh&(clock>0)&seen[prev]&(objects[prev][...,7]==eye[...,7])
    view = t[...,3:5]+.9*weapon[...,4:6]
    bearing = goal-view
    change = np.linalg.norm((bearing-offset[prev]+np.roll(view,1,axis=1)+180)%360-180,axis=-1)
    for name,mask in [('one',one),('first',one&start),('first5-30',start&far),
                      ('5-30',far),('5-30 located',far&(distance[...,0]<=8)),('near',aligned),
                      ('5-30 ready',far&ready),('5-30 score positive',far&(peak[...,0,2]>0)),
                      ('5-30 both located',far&(distance<=8).all(-1)),
                      ('5-30 slow',far&~fresh&(last_turn<2)),('5-30 fast',far&~fresh&(last_turn>=2)),
                      ('5-30 reverse',far&~fresh&(last_turn>=2)&against),
                      ('reverse located',reverse&(distance<=8).all(-1)),
                      ('reverse confident',reverse&(distance<=8).all(-1)&(peak[...,2]>0).all(-1)),
                      ('initiate located',far&~fresh&(last_turn<.5)&(distance<=8).all(-1)),
                      ('stable bearing',consecutive&(change<.25)),
                      ('moving bearing',consecutive&(change>=1.)),
                      ('5-30 continue',far&~fresh&(last_turn>=2)&~against),
                      ('near ready',aligned&ready),('middle',one&(angle>2)&(angle<5)),
                      ('5-30 same side',far&(eye[...,5]>0)),('5-30 other side',far&(eye[...,5]==0)),
                      ('5-30 close',far&(eye[...,2]<800)),('5-30 far',far&(eye[...,2]>=800)),
                      ('5-30 quiet',far&(np.abs(weapon[...,4:6]).sum(-1)<.05)),
                      ('30+',one&(angle>=30))]:
        if not mask.any():
            continue
        stats = []
        for j in range(2):
            gain = closer[mask,j]
            aim = xy[mask,j]
            d = angle[mask]
            stats.append(dict(n=int(mask.sum()),worlds=int(mask.any(1).sum()),
                  angle=float(d.mean()),top8=pct(distance[mask,j]<=8),
                  top16=pct(distance[mask,j]<=16),located=pct(locked[mask,j]),
                  active=pct(peak[mask,j,2]>0),
                  closer=pct(gain>0),mean_gain=float(gain.mean()),med_gain=float(np.median(gain)),
                  half=pct(gain>=.5*d),cross=pct(moved[mask,j]<=2),
                  yaw_toward=pct((aim[:,0]*goal[mask,0])>0),fire=pct(trigger[mask,j]),
                  follows_last=pct((aim*last_delta[mask]).sum(-1)>0),
                  speed=float(np.linalg.norm(aim,axis=-1).mean())))
        groups[name] = stats
    # Resample whole starts. Decision frames in an encounter are correlated.
    bootstrap = np.random.default_rng(20261220).integers(len(t),size=(10000,len(t)))
    diffs = {}
    for label,metric,mask in [('top8',distance<=8,far),('correction',closer,far),
                              ('both_located_gain',closer,far&(distance<=8).all(-1)),
                              ('closer',closer>0,far),('near_ready_fire',trigger,aligned&ready),
                              ('far_ready_fire',trigger,far&ready)]:
        by_match = ((metric[...,1].astype(float)-metric[...,0])*mask).sum(1)
        delta = by_match[bootstrap].sum(1)/np.maximum(mask.sum(1)[bootstrap].sum(1),1)
        diffs[label] = np.quantile(delta,[.025,.975]).tolist()
    return world,dict(overall=result,encounters=encounters,paired=groups,other_minus_new_95=diffs)


def main(root):
    results = {}
    for arm in ('sticky50','old','mouse','fire','both','keys','independent','bot_bc','bot_success','gain'):
        if not all((root/f'{arm}-{i}.npz').exists() for i in range(4)):
            continue
        data, matches = load(root,arm)
        worlds, report = examine(data,arm)
        if arm=='sticky50':
            ref = worlds
        report['benchmark_parity'] = matches
        if matches and not all(matches):
            raise RuntimeError(f'{arm} differs from the original benchmark')
        if 'sticky50' in results:
            ci = paired(worlds,ref)
            report['vs_sticky50_95'] = {k:ci[k] for k in ('kills_min','kd','damage_min')}
        results[arm] = report
        print(arm,'parity',matches)
        print(' '.join(f'{k}={v:.3f}' for k,v in report['overall'].items() if k in
            ('kills','deaths','kd','damage_min','sightings','centered_pct','shots','near_ready_shot_pct',
             'near_ready_moving_pct','damage_shot','firing_pct','seen_fire_pct','empty_fire_pct','turn_p99')))
        print(json.dumps(report['encounters']['5-30']))
        if arm in ('sticky50','old','independent'):
            print('driver   n   angle    top8   located   closer   mean_gain    half   cross   fire   speed   (new/old)')
            for name,(a,b) in report['paired'].items():
                print(name,a['n'],round(a['angle'],2),' '.join(f'{a[k]:.2f}/{b[k]:.2f}' for k in
                      ('top8','located','closer','mean_gain','half','cross','fire','speed')))
        del data
    if not results:
        raise RuntimeError('no complete arms')
    (root/'report.json').write_text(json.dumps(results,indent=2,allow_nan=False,default=float)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step',type=int)
    args = parser.parse_args()
    main(Path('/out/squad7/study19/pro19/null_xy_deep/ppo/combat')/f'step{args.step}')
