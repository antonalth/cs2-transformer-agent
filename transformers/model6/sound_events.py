"""Causal sound sources. Only this module sees full demo poses and game events."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import numpy as np

from .audio_mixer import Event, ID, SHOTS
from .sound_map import Geometry, unpack
from .sound_cues import mode, version, enhance, reload_cues, FIRST_CONTACT, STEP_THRESHOLD, HARD_LANDING, interval

EFFECTS = {
    "weapon_fire": "shot",
    "player_sound": "step",
    "weapon_reload": "reload",
    "weapon_zoom": "zoom",
    "player_death": "death",
    "player_hurt": "hit",
    "hegrenade_detonate": "he",
    "flashbang_detonate": "flash",
    "smokegrenade_detonate": "smoke",
    "inferno_startburn": "molotov",
    "grenade_bounce": "bounce",
    "bomb_planted": "plant",
    "bomb_begindefuse": "defuse",
    "bomb_exploded": "bomb",
}
WORLD = {"he", "flash", "smoke", "molotov", "bounce"}
# Rounded quiet decile from sound_calibration.py. No corresponding Anubis
# recordings exist, so it uses the median proxy. Levels refer to stereo RMS.
ROOM = {
    "de_ancient": -55,
    "de_dust2": -62,
    "de_inferno": -50,
    "de_mirage": -55,
    "de_nuke": -50,
    "de_overpass": -53,
    "de_anubis": -55,
}


def inventory(split, per_map, skip=0):
    games = defaultdict(lambda: defaultdict(list))
    for line in Path("/work/recordings.jsonl").read_text().splitlines():
        clip = json.loads(line)
        if clip["split"] == split and clip["freeze"] and clip["map"] != "de_train":
            games[clip["map"]][clip["demo"]].append(clip)
    return [
        matches[key]
        for name, matches in sorted(games.items())
        for key in sorted(matches)[skip : skip + per_map]
    ]


@dataclass(slots=True)
class Source:
    kind: str
    who: int
    gun: int = 0
    xyz: tuple | None = None
    silenced: bool | None = None
    variant: int = 0
    gain: float = 1.


def parse(parser, *, enriched=False, landings=None):
    table = defaultdict(list)
    for name, frame in parser.parse_events(list(EFFECTS)):
        for row in frame.itertuples(index=False):
            kind = EFFECTS[name]
            gun, point, silenced = 0, None, None
            if kind == "step" and not row.step:
                if not enriched or row.radius != 597:
                    continue
                kind = 'scope_marker'
            if kind == "shot":
                gun = ID.get(row.weapon.removeprefix("weapon_"), 0)
                if gun not in SHOTS:
                    continue
                silenced = bool(row.silenced) if hasattr(row, "silenced") else None
            if kind == "hit" and row.hitgroup == 1:
                kind = "headshot"
            if kind in WORLD:
                point = (row.x, row.y, row.z)
            try:
                who = int(row.user_steamid)
            except (ValueError, TypeError):
                if point is None and kind != "bomb":
                    continue
                who = -1
            t = int(row.tick)
            table[t].append(Source(kind, who, gun, point, silenced, (t * 1103515245 + who) % 2147483647))
    return enhance(parser,table,landings) if enriched else dict(table)


@lru_cache(maxsize=7)
def replay_events(sha, enriched=True):
    from demoparser2 import DemoParser

    return parse(DemoParser("/archive/demos/" + sha + ".dem"), enriched=enriched)


@lru_cache(maxsize=7)
def geometry(name):
    return Geometry(name)


@lru_cache(maxsize=1)
def bank():
    import os
    from .audio_mixer import Bank

    sources = Bank("/work/audio")
    if os.getenv('M7_HRTF')=='steam':
        from .sound_steam import filters
        sources.hrtf = filters()
        sources.steam = True
    return sources


def create_source(src, pose, owner, offset, weapon=0):
    kind = src.kind
    if src.xyz is not None:
        xyz, team, owner = src.xyz, 3, -1
    else:
        if pose is None or not np.isfinite(pose[:7]).all():
            return None
        height = 20 if kind in ("step", "land", "jump", "plant", "defuse") else 60 - 18 * pose[5]
        xyz = (pose[0], pose[1], pose[2] + height)
        team = int(pose[6])
    return Event(
        kind,
        xyz,
        weapon=src.gun or weapon,
        owner=owner,
        offset=offset,
        variant=src.variant,
        team=team,
        silenced=src.silenced,
        gain=src.gain,
    )


class Strides:
    """Fallback only where the demo lacks step packets, and for live worlds."""

    def __init__(self, n):
        self.distance = np.zeros(n, np.float32)

    def advance(self, previous, current, changed):
        delta = np.linalg.norm(current[:, :2] - previous[:, :2], axis=1)
        audible = (
            (current[:, 7] > 0)
            & (previous[:, 7] > 0)
            & (current[:, 8] == 0)
            & (current[:, 5] < 0.3)
            & (delta > 130 / 16)
            & (delta < 40)
            & ~changed
        )
        self.distance[~audible] = 0.0
        self.distance[audible] += delta[audible]
        due = np.flatnonzero(self.distance >= 74.0)
        self.distance[due] -= 74.0
        return due


class Scene:
    """A listener bank with a shared acoustic environment and per-seat life boundaries."""

    def __init__(self, name, seats=5, *, occlusion=True, ambient=True, seed=0):
        from .audio_ambient import Ambient
        from .audio_mixer import Mixer

        self.geo = geometry(name)
        self.mix = Mixer(bank(), seats=seats)
        self.occlusion = occlusion
        self.physics = mode()=="physics" or bool(version())
        self.correction = None
        if version():
            from .sound_fit import Correction
            self.correction = Correction()
        self.room = np.zeros(seats,np.float32)
        self.seats = seats
        self.ambient = Ambient("/work/audio/ambient", name, seats, ROOM[name], seed) if ambient else None
        self.reset()

    def reset(self):
        self.mix.reset()
        self.room.fill(0)
        self.frame=0
        if self.ambient is not None:
            self.ambient.reset()
        self.plant = None
        self.emitted = 0

    def render(self, poses, sounds, live, fresh):
        ears = poses[:, :5].copy()
        ears[:, 2] += 64 - 18 * poses[:, 5]
        block = None
        adjustment = None
        if self.physics:
            if self.frame%4==0 or fresh.any():
                enclosure=self.geo.enclosure(ears)
                self.room[:] = np.where(fresh,enclosure,.62*self.room+.38*enclosure)
            self.frame+=1
        if sounds:
            surface, block = self.geo.trace(ears, [s.xyz for s in sounds], physics=self.physics)
            for i, s in enumerate(sounds):
                if s.kind in ("step", "land"):
                    from dataclasses import replace

                    sounds[i] = replace(s, surface=str(surface[i]))
                if s.owner >= 0:
                    block[s.owner, i] = 0.0
            self.emitted += len(sounds)
            if self.correction is not None:
                adjustment=self.correction(ears,sounds,block,self.room)
            self.last_block=block
        pcm = self.mix.render(
            ears, sounds, occlusion=block if self.occlusion else None, live=live, fresh=fresh,
            room=self.room if self.physics else None, correction=adjustment,
            eq=self.correction.eq if self.correction is not None else None
        )
        if self.ambient is not None:
            self.ambient.add(pcm, live, fresh, self.room if self.physics else None)
        return pcm

    def at(self, table, t, lookup, owners, status=None):
        sounds = []
        for tick in range(t, t + 4):
            for src in table.get(tick, ()):
                pose = lookup(tick, src.who)
                if src.kind == "bomb":
                    if self.plant is None:
                        continue
                    src = Source("bomb", -1, xyz=self.plant)
                gun = 0 if status is None else status.get(src.who, 0)
                s = create_source(src, pose, owners.get(src.who, -1), 375 * (tick - t), gun)
                if s is None:
                    continue
                if s.kind == "plant":
                    self.plant = s.xyz
                sounds.append(s)
        return sounds

    def replay(self, demo, clip, status, table=None):
        """One clip. The frame at tick t sees only the samples from [t-4,t)."""
        start, end, _, slots, _ = clip
        table = replay_events(demo.sha, mode() != "legacy") if table is None else table
        has_steps = any(s.kind == "step" for sounds in table.values() for s in sounds)
        strides = Strides(10)
        self.reset()
        all_poses = demo.state[start:end, :90].reshape(-1, 10, 9)
        timestamps = demo.tick[start:end]
        ids = {int(k): i for i, k in enumerate(demo.ids[start])}
        owners = {int(demo.ids[start, slot]): j for j, slot in enumerate(slots)}
        if not (np.diff(timestamps) == 4).all() or not (demo.ids[start:end] == demo.ids[start]).all():
            raise ValueError("replay crosses camera cut")
        out = np.zeros((self.seats, len(timestamps), 2, 1500), np.float32)
        fresh = np.ones(self.seats, bool)
        listeners = np.zeros((self.seats, 9), np.float32)
        for k, t in enumerate(timestamps[:-1]):
            poses = all_poses[k]
            listeners[: len(slots)] = poses[slots]
            live = listeners[:, 7] > 0
            weapons = {who: int(status[start + k, i, 6]) for who, i in ids.items()}

            def lookup(tick, who):
                if who in ids:
                    return poses[ids[who]]

            sounds = self.at(table, int(t), lookup, owners, weapons)
            if k > 0 and not has_steps:
                due = strides.advance(all_poses[k - 1], poses, np.zeros(10, bool))
                for i in due:
                    owner = owners.get(int(demo.ids[start, i]), -1)
                    sounds.append(create_source(Source("step", i, variant=k + i), poses[i], owner, 0))
            out[:, k + 1] = self.render(listeners, sounds, live, fresh)
            fresh = ~live
        # Return only the packed live frames used by squad69_stream.read_clip.
        mask = np.zeros(out.shape[:2], bool)
        mask[: len(slots)] = all_poses[:, slots, 7].T > 0
        return out[mask]


def utility(prev, cur, tick):
    """Compare projectiles, persistent effects and the planted bomb between observations."""
    for j in np.flatnonzero((prev[:, 3] != 0) | (cur[:, 3] != 0)):
        p, c = prev[j], cur[j]
        kind = None
        point = c[:3]
        if j < 8:
            if p[3] != c[3]:
                kind = {1: "he", 2: "flash"}.get(p[3])
                point = p[:3]
            elif c[4] > p[4]:
                kind = "bounce"
        elif j < 16 and c[4] > p[4]:
            kind = "smoke" if j < 12 else "molotov"
        elif j == 16 and c[3]:
            if not p[3]:
                kind = "plant"
            elif p[4] > 0 >= c[4]:
                kind = "bomb"
            elif c[5] > p[5]:
                kind = "defuse"
        if kind:
            yield Event(kind, tuple(point), variant=tick + int(j))


@lru_cache(maxsize=64)
def team_slots(n, first, count):
    """Match rounds.cu player_at, including teams that wrap within their side."""
    half=n//2
    if not (0<=first<n<=30 and n%2==0 and 1<=count<=half):
        raise ValueError('listener indices')
    slots=(first//half)*half+(first+np.arange(count))%half
    return slots, {int(p):s for s,p in enumerate(slots)}


class Live:
    """One running cs2.c world. Sample after each four-tick transition."""

    def __init__(self, seats=5, *, seed=0, ambient=True):
        self.scene = Scene("de_dust2", seats, seed=seed, ambient=ambient)
        self.prev = self.clock = None
        self.stride = Strides(30)

    def _ticks(self, previous, tick, owners, old_fx, ticks):
        """Generate cues at the internal tick, including death before DM respawn."""
        from dataclasses import replace
        if ticks.shape != (4,582):
            raise ValueError('expected four compact engine snapshots')
        actors = ticks[:,:480].reshape(4,30,16)
        effects = ticks[:,480:].reshape(4,17,6)
        if actors[-1,0,6]==0:
            # A terminal transition can end partway through the four-tick block.
            n=int((actors[:,0,6]!=0).sum())
            if not n:
                return []
            actors=actors.copy()
            effects=effects.copy()
            actors[n:]=actors[n-1]
            effects[n:]=effects[n-1]
        before = np.concatenate((previous[None],actors[:3]))
        alive = actors[...,7]>0
        was = before[...,7]>0
        same = (actors[...,9]==before[...,9]) & was & alive
        shots = same & ((actors[...,10]<before[...,10]) | (actors[...,14]>before[...,14]))
        sounds=[]
        vertical=(before[...,2]-actors[...,2])*64
        fall=np.concatenate((self.fall[None],vertical[:3]))
        self.fall=vertical[-1].copy()
        def emit(k,i,kind):
            pose=before[k,i] if kind=='death' else actors[k,i]
            owner=owners.get(i,-1)
            gun=int(pose[9])
            if kind in ('draw','shot','clipout','clipin') and gun not in SHOTS:
                return
            soft=kind=='land' and fall[k,i]<HARD_LANDING
            src=Source('step' if soft else kind,i,gun,variant=((tick+k)*23+i*61)%2147483647,
                       gain=.25 if soft else 1.)
            sounds.append(create_source(src,pose,owner,375*int(k)))
        moving=alive & was
        for kind,mask in (
            ('shot',shots), ('zoom',same & (actors[...,13]>before[...,13])),
            ('unzoom',same & (actors[...,13]<before[...,13]) & ~shots),
            ('draw',moving & ~same), ('death',was & ~alive),
            ('hit',moving & (actors[...,7]<before[...,7])),
            ('jump',moving & (actors[...,8]>before[...,8]) & (actors[...,2]-before[...,2]>1)),
            ('land',moving & (actors[...,8]<before[...,8])),
        ):
            for k,i in zip(*np.where(mask)):
                emit(int(k),int(i),kind)
        speed=np.linalg.norm(actors[...,:2]-before[...,:2],axis=2)*64
        running=moving & (actors[...,8]==0) & (before[...,8]==0) & (actors[...,5]<.3)
        running &= (speed>=STEP_THRESHOLD)&(speed<500)
        starts = same & (actors[...,12]>before[...,12])
        for k in range(4):
            now=tick-4+k
            if old_fx is not None:
                sounds.extend(replace(v,offset=k*375) for v in utility(old_fx,effects[k],now))
            old_fx=effects[k]
            self.next_step[running[k] & (self.next_step<now)] = now+FIRST_CONTACT
            for i in np.flatnonzero(running[k] & (self.next_step==now)):
                emit(k,int(i),'step')
                self.next_step[i]=now+interval(speed[k,i])
            for i in np.flatnonzero(starts[k]):
                self.reloading[i]=now
            for i,start in list(self.reloading.items()):
                if not same[k,i] or actors[k,i,12]<=0:
                    del self.reloading[i]
                    continue
                for delay,kind in reload_cues(int(actors[k,i,9])):
                    if now==start+delay:
                        emit(k,int(i),kind)
        return sounds

    def step(self, cur, meta, effects=None, ticks=None):
        n, first, tick, ep = map(int, meta)
        seats,owners = team_slots(n,first,self.scene.seats)
        if self.clock != (tick, ep):
            self.scene.reset()
            self.prev = None
            self.stride.distance.fill(0)
            self.reloading={}
            self.fall=np.zeros(30,'f')
            self.next_step=np.full(30,-1,dtype=np.int64)
        self.clock = tick + 4, ep
        prev, self.prev = self.prev, cur.copy()
        old = getattr(self, "effects", None)
        self.effects = effects.copy() if effects is not None else None
        if prev is None:
            return np.zeros((self.scene.seats, 2, 1500), np.float32)
        alive = cur[:, 7] > 0
        reset = (cur[:, 11] != prev[:, 11]) | ((prev[:, 7] <= 0) & alive)
        same = (cur[:, 9] == prev[:, 9]) & ~reset
        if ticks is not None:
            sounds=self._ticks(prev,tick,owners,old,ticks)
            self.next_step[reset]=-1
            self.fall[reset]=0
            for i in np.flatnonzero(reset):
                self.reloading.pop(i,None)
            pcm=self.scene.render(prev[seats],sounds,alive[seats],reset[seats])
            pcm[reset[seats] | ~alive[seats]]=0.
            return pcm
        sounds = list(utility(old, effects, tick)) if old is not None and effects is not None else []

        def emit(i, kind):
            who = owners.get(i,-1)
            s = Source(kind, i, int(cur[i, 9]), variant=(tick * 23 + i * 61) % 2147483647)
            sounds.append(create_source(s, cur[i], who, 0))

        for i in self.stride.advance(prev, cur, reset):
            emit(i, "step")
        fired = same & (prev[:, 7] > 0) & ((cur[:, 10] < prev[:, 10]) | (cur[:, 14] > prev[:, 14]))
        for i in np.flatnonzero(fired):
            if int(cur[i, 9]) in SHOTS:
                emit(i, "shot")
        for kind, mask in (
            ("zoom", same & (cur[:, 13] > prev[:, 13])),
            ("unzoom", same & (cur[:, 13] < prev[:, 13]) & (cur[:, 15] <= 0)),
            ("reload", same & (cur[:, 12] > prev[:, 12])),
            ("bolt", same & (cur[:, 12] == 0) & (prev[:, 12] > 0)),
            ("land", (prev[:, 8] > 0) & (cur[:, 8] == 0) & ~reset),
            ("draw", ~same & ~reset),
            ("hit", ~reset & (cur[:, 7] < prev[:, 7])),
        ):
            for i in np.flatnonzero(mask & alive):
                emit(i, kind)
        for i in np.flatnonzero((cur[:, 11] > prev[:, 11]) & (prev[:, 7] > 0)):
            sounds.append(create_source(Source("death", i, variant=tick + i), prev[i], -1, 0))
        pcm = self.scene.render(prev[seats], sounds, alive[seats], reset[seats])
        pcm[reset[seats] | ~alive[seats]] = 0.0
        return pcm

    def clip(self, states, ticks=None):
        self.clock = None
        snapshots = unpack(states)
        return np.stack([self.step(*s, ticks=None if ticks is None or k==0 else ticks[k-1])
                         for k,s in enumerate(zip(*snapshots, strict=True))],axis=1)
