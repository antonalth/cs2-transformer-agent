"""Reconstruct missing first-person and world cues. Times here are 64 Hz ticks."""

from collections import defaultdict
import os

import numpy as np

from .audio_mixer import SHOTS


def mode():
    value = os.getenv('M7_SOUND', 'physics')
    if value not in ('legacy', 'events', 'physics', 'learned', 'calibrated','balanced'):
        raise ValueError(f'unknown M7_SOUND {value}')
    return value


def version():
    return {'learned':1,'calibrated':2,'balanced':3}.get(mode(),0)


def weights_path(revision):
    from pathlib import Path
    prefix='steam_' if os.getenv('M7_HRTF')=='steam' else ''
    return Path('/reports')/f'{prefix}acoustic_v{revision}.npz'


def profile():
    import hashlib
    from pathlib import Path
    cfg = {} if mode()=='legacy' else {'sound_profile':mode()}
    if os.getenv('M7_HRTF')=='steam':
        cfg['sound_steam']=hashlib.sha256(Path('/steam/libphonon.so').read_bytes()).hexdigest()
    if version():
        fit=weights_path(version())
        cfg['sound_sha256']=hashlib.sha256(fit.read_bytes()).hexdigest()
    return cfg


# Elapsed ticks within the current uninterrupted animation. The two common rifle
# sequences use the observed mechanical peaks. Other families are approximations.
def reload_cues(gun):
    if gun == 4:
        return ((22, 'clipout'), (72, 'clipin'), (105, 'bolt'))
    if gun in (5, 8):
        return ((27, 'clipout'), (88, 'clipin'), (119, 'bolt'), (138, 'boltforward'))
    if gun in (6, 16):
        return ((22, 'clipout'), (78, 'clipin'), (118, 'bolt'), (137, 'boltforward'))
    if gun in (1, 2, 3, 13, 14, 15, 18, 19, 20, 21):
        return ((14, 'clipout'), (61, 'clipin'))
    return ((20, 'clipout'), (70, 'clipin'), (100, 'bolt'))


def rising(a):
    return np.flatnonzero(a & ~np.r_[False, a[:-1]])


STEP_THRESHOLD = 140
FIRST_CONTACT = 18
HARD_LANDING = 250


def interval(speed):
    return 20 if speed >= 220 else 26


def clock_steps(ticks, speed, ground, crouched):
    """Wait for foot contact on run onset. Restart if a scheduled contact was missed."""
    indices = np.flatnonzero(ground & ~crouched & (speed >= STEP_THRESHOLD) & (speed < 500))
    out = []
    k = 0
    times = ticks[indices]
    due = None
    while k < len(indices):
        i = indices[k]
        if ticks[i] == due:
            out.append(i)
            due = ticks[i] + interval(speed[i])
        else:
            due = ticks[i] + FIRST_CONTACT
        k = times.searchsorted(due)
    return np.asarray(out, dtype=int)


def enhance(parser, table, landings=None):
    """Replace coarse weapon triggers with animation phases and retain real packet clocks."""
    from .pov_data import item_id
    from .sound_events import Source

    fields = ['active_weapon_name', 'is_scoped', 'is_in_reload', 'm_zoomLevel',
              'health', 'is_airborne', 'X', 'Y', 'Z', 'duck_amount']
    data = parser.parse_ticks(fields)
    guns = {s:item_id(s) for s in data.active_weapon_name.unique()}
    data['gun'] = data.active_weapon_name.map(guns).fillna(-1)
    has_steps = any(s.kind=='step' for row in table.values() for s in row)
    triggers = defaultdict(set)
    for t, row in table.items():
        for s in row:
            if s.kind in ('zoom','scope_marker'):
                triggers[s.who].add(t)
        row[:] = [s for s in row if s.kind not in ('reload','zoom','scope_marker')]
    for uid, group in data.groupby('steamid'):
        who = int(uid)
        if not who or group.health.max() <= 0:
            continue
        if not group.tick.is_monotonic_increasing:
            group = group.sort_values('tick')
        t = group.tick.to_numpy(dtype=np.int64)
        if len(t)<2:
            continue
        weapon = group.gun.to_numpy(dtype=int)
        alive = group.health.to_numpy(dtype=float)>0
        ok = alive & np.roll(alive,1) & (np.diff(t,prepend=-2)==1)
        same = ok & (weapon==np.roll(weapon,1))
        air = group.is_airborne.to_numpy(dtype=bool,na_value=False)
        loading = group.is_in_reload.to_numpy(dtype=bool,na_value=False)
        zoom = np.where(group.is_scoped.to_numpy(dtype=bool,na_value=False),
                        np.where(group.m_zoomLevel.to_numpy()==2,2,1),0)
        delta = np.diff(group[['X','Y','Z']].to_numpy(dtype=float), axis=0, prepend=np.nan)

        def add(i, kind, tick=None, gain=1.):
            tick = int(t[i] if tick is None else tick)
            table.setdefault(tick, []).append(Source(kind,who,int(weapon[i]),variant=(tick*23+who)%2147483647,gain=gain))

        for i in np.flatnonzero(same & loading & ~np.roll(loading,1)):
            if weapon[i] not in SHOTS:
                continue
            prev = i
            for wait, kind in reload_cues(weapon[i]):
                j = i+wait
                if j>=len(t) or not (loading[prev:j+1] & same[prev:j+1]).all():
                    break
                add(j,kind)
                prev=j
        for i in np.flatnonzero(ok & ~same & (weapon>0) & ~loading):
            if weapon[i] in SHOTS:
                add(i,'draw')
        for i in np.flatnonzero(same & (zoom!=np.roll(zoom,1))):
            # Automatic unscoping after a shot is silent. Manual unzoom has a packet.
            marked = any(int(t[i])-lag in triggers[who] for lag in (0,1))
            if zoom[i] or marked:
                add(i,'zoom' if zoom[i] else 'unzoom')
        # Jump and landing packets can also be labelled "step". Replace only
        # coincident contacts. Don't delete previous or future footsteps.
        for i in np.flatnonzero(ok & (air!=np.roll(air,1))):
            if air[i] and not (delta[i,2] > 1):
                continue
            if not air[i] and (i < 2 or delta[i-1,2]>-1):
                continue
            if not air[i] and landings is not None:
                # Score all ground contacts against the same reference windows,
                # including quiet contacts which no longer play a loud sample.
                landings.setdefault(int(t[i]),[]).append(Source('land',who,int(weapon[i])))
            # A small change of ground height doesn't warrant a jump impact.
            # Keep the actual, quieter foot contact packet when it exists.
            if not air[i] and -64*delta[i-1,2]<HARD_LANDING:
                if not has_steps:
                    add(i,'step',gain=.25)
                continue
            for lag in (0,1):
                row = table.get(int(t[i])+lag,[])
                row[:] = [s for s in row if s.who != who or s.kind != 'step']
            add(i,'jump' if air[i] else 'land')
        if not has_steps:
            speed=np.linalg.norm(delta[:,:2],axis=1)*64
            for i in clock_steps(t,speed,ok & ~air & ~np.roll(air,1),group.duck_amount.to_numpy()>=.3):
                add(i,'step')
    return {t:ss for t,ss in table.items() if ss}
