"""Causal CPU stereo for 16 Hz POVs. Inputs use cs2.c world units and degrees."""
from dataclasses import dataclass
import ctypes as C
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

RATE, SAMPLES = 24000, 1500
GUN_NAMES = ("knife glock usp_silencer deagle ak47 m4a1 awp c4 m4a1_silencer galilar famas mp9 "
             "mac10 fiveseven p250 tec9 ssg08 hegrenade hkp2000 elite cz75a revolver mp7 mp5sd "
             "ump45 p90 bizon nova xm1014 mag7 sawedoff m249 negev sg556 aug g3sg1 scar20 taser").split()
ID = {gun:i for i,gun in enumerate(GUN_NAMES)}
ID.update(usp=2, usps=2, m4a4=5, m4a1s=8, galil=9, scout=16, sg553=33, mp5=23)
PREFIX = {i:'weapon_'+{2:'usp',5:'m4a4',8:'m4a1',23:'mp5'}.get(i,gun)
          for i,gun in enumerate(GUN_NAMES) if i not in (0,7,17)}
SHOTS = {i:k+'.single' for i,k in PREFIX.items()}
SHOTS.update({2:'weapon_usp.silencedshot',8:'weapon_m4a1.silenced'})
EFFECTS = {
    'jump':'default.walkjump','death':'player.death','hit':'player.damagebody.onlooker',
    'headshot':'player.damageheadshot.onlooker','he':'basegrenade.explode',
    'flash':'flashbang.explode','smoke':'basesmokeeffect.sound','molotov':'molotov.start',
    'bounce':'hegrenade.bounce','plant':'c4.plant','defuse':'c4.disarmstart',
    'bomb':'c4.explode','beep':'c4.plantsound','ricochet':'fx_ricochetsound.ricochet',
}
SURFACE = ('concrete','wood','solidmetal','glass','concrete')
ALIASES = {'metal':'solidmetal','grate':'metalgrate','vent':'metalvent','vents':'metalvent',
           'stone':'concrete','asphalt':'concrete','wooden':'wood'}
MECHANICAL = {'draw':('draw',), 'reload':('clipout',), 'clipout':('clipout',), 'clipin':('clipin',),
              'boltforward':('boltforward',), 'bolt':('boltback','boltpull','boltforward'), 'zoom':('zoom',),'unzoom':('zoomout',)}


@dataclass(frozen=True, slots=True)
class Event:
    """One discrete source sound. Offset in 24 kHz samples, owner is local seat or -1."""
    kind: str
    xyz: tuple[float,float,float]
    weapon: int | str = 4
    surface: str | int = 'concrete'
    owner: int = -1
    offset: int = 0
    variant: int = 0
    gain: float = 1.
    team: int = 3
    silenced: bool | None = None


@lru_cache(maxsize=1)
def _library():
    path=Path(__file__).with_suffix('.cpp')
    with tempfile.TemporaryDirectory(prefix='model6-mixer-') as tmp:
        dst=Path(tmp)/'mix.so'
        subprocess.run(['g++','-std=c++17','-O3','-march=native','-ffp-contract=fast',
                        f'-DM6_TRIGGER_BYTES={TRIGGER.itemsize}','-DM6_MIXER_ABI=3',
                        '-shared','-fPIC',str(path),'-o',str(dst)],check=True,timeout=60)
        lib=C.CDLL(str(dst))
    p,i=C.c_void_p,C.c_int
    lib.audio_new.argtypes=[i]
    lib.audio_new.restype=p
    lib.audio_destroy.argtypes=[p]
    lib.audio_reset.argtypes=[p]
    lib.audio_render_v3.argtypes=[p,p,i,p,p,i,p,p,i,p,p,p,p,i,p,p]
    lib.audio_render_v3.restype=lib.audio_destroy.restype=lib.audio_reset.restype=None
    return lib


TRIGGER = np.dtype([('index','i4',5),('spatial','f4',6)])

# Own gain, remote gain and maximum left/right level correction in dB.
# Calibrated against the six-map development recordings at 24 kHz.
LEVELS = {'step':(1.,2.,3.35), 'land':(1.,2.,3.35), 'shot':(.8,1.58,.5)}


def _array(x, shape, dtype=np.float32):
    v=np.ascontiguousarray(x,dtype=dtype)
    if v.shape!=shape or not np.isfinite(v).all():
        raise ValueError(f'Expected finite {shape} array, got {v.shape}')
    return v


class Bank:
    """Load immutable filters, sample data and distance tables once per process."""
    def __init__(self,path):
        root=Path(path)
        doc=json.loads((root/'index.json').read_text())
        self.rows=doc['events']
        self.surfaces=doc['surfaces']
        self.pcm=np.load(root/'pcm.npy',mmap_mode='r')
        if (doc['rate']!=RATE or self.pcm.dtype!=np.float32 or not self.pcm.flags.c_contiguous
            or self.pcm.ndim!=2 or self.pcm.shape[0]!=3 or self.pcm.shape[1]>=2**30):
            raise ValueError('invalid audio bank layout')
        self.hrtf=_array(np.load(root/'hrtf.npy'),(19,72,2,96))
        self.steam=False
        self.curves=np.zeros((len(self.rows),12002),np.float32)
        d=np.arange(self.curves.shape[1]-1)
        for i,row in enumerate(self.rows.values()):
            row['id']=i
            if not isinstance(row['delay'],int) or not 0<=row['delay']<=RATE*60:
                raise ValueError('invalid audio delay')
            for pos,n in row['clips']:
                if not (isinstance(pos,int) and isinstance(n,int) and n>0 and
                        pos>=96 and pos+n+96<=self.pcm.shape[1]):
                    raise ValueError('invalid sample offsets')
            curve=row['distance'] or [[0,1],[1100,0]]
            x,y=zip(*sorted(curve))
            self.curves[i,:-1]=np.interp(d,x,y,right=0)
            self.curves[i,-1]=np.clip(row['occlusion'],0.,1.)
        if not np.isfinite(self.curves).all():
            raise ValueError('invalid attenuation curves')

    def name(self,event):
        k=event.kind
        if k in EFFECTS:
            return EFFECTS[k]
        if k in ('step','land'):
            surface=event.surface
            if isinstance(surface,str):
                surface=ALIASES.get(surface.lower(),surface.lower())
            else:
                surface=SURFACE[surface] if 0<=surface<len(SURFACE) else 'concrete'
            side='t' if event.team==2 else 'ct'
            name=self.surfaces.get(side+'/'+surface,f'{side}_{surface}.stepleft')
            if k=='land':
                name='land_'+name.split('_',1)[-1]
            return name if name in self.rows else ('land' if k=='land' else side)+'_concrete.stepleft'
        wid=event.weapon
        if isinstance(wid,str):
            wid=ID.get(wid.lower().removeprefix('weapon_').replace('-',''))
        if k=='shot':
            if wid in (2,8) and event.silenced is not None and not event.silenced:
                return PREFIX[wid]+'.single'
            if wid not in SHOTS:
                raise ValueError(f'Unknown firearm {event.weapon!r}')
            return SHOTS[wid]
        if k in MECHANICAL:
            for suffix in MECHANICAL[k]:
                name=PREFIX.get(wid,'')+'.'+suffix
                if name in self.rows and self.rows[name]['clips']:
                    return name
            if k=='boltforward': return 'weapon_awp.boltforward'
            fallback='weapon_awp.' if k in ('zoom','unzoom') else 'weapon_ak47.'
            return fallback+('boltpull' if k=='bolt' else MECHANICAL[k][0])
        raise ValueError(f'Unknown audio event {k!r}')


class Mixer:
    """CPU stereo per seat. One render = 4 x 64 Hz game ticks, including leading silence.

    listeners are eye xyz and yaw, optional pitch in degrees (+down). Blockage is
    [seats,events] from 0 to 1, sampled on trigger. Death and fresh views clear
    the relevant tails. One instance owns one world's mutable playback state.
    fast_tails uses shorter directional filters after 250 ms, preserving onsets.
    """
    def __init__(self,path,seats=5,*,volume=.35,fast_tails=False):
        self.bank=path if isinstance(path,Bank) else Bank(path)
        if not isinstance(seats,int) or not 1<=seats<=4096:
            raise ValueError('invalid seat count')
        self.seats=seats
        self.volume=volume
        self._fast_tails=bool(fast_tails)
        self.lib=_library()
        self._ptr=self.lib.audio_new(seats)

    def __del__(self):
        if getattr(self,'_ptr',None):
            self.lib.audio_destroy(self._ptr)

    def reset(self):
        self.lib.audio_reset(self._ptr)

    def render(self,listeners,events=(),occlusion=None,live=None,fresh=None,*,room=None,correction=None,eq=None):
        n=self.seats
        live=np.ones(n,np.uint8) if live is None else _array(live,(n,),np.uint8)
        fresh=np.zeros(n,np.uint8) if fresh is None else _array(fresh,(n,),np.uint8)
        ears=np.asarray(listeners,dtype=np.float32)
        if ears.shape==(n,4):
            ears=np.column_stack([ears,np.zeros(n,np.float32)])
        if ears.shape!=(n,5):
            raise ValueError('expected XYZ and yaw, optionally pitch, for each seat')
        if not live.all():
            ears=ears.copy()
            ears[live==0]=0
        ears=_array(ears,(n,5))
        events=tuple(events)
        count=len(events)
        block = (np.zeros((n,count),np.float32) if occlusion is None
                 else _array(occlusion,(n,count)).clip(0,1))
        bank=self.bank
        triggers=[]
        source=[]
        for j,ev in enumerate(events):
            if not (0<=ev.offset<SAMPLES and -1<=ev.owner<n and 0<=ev.gain<=100 and len(ev.xyz)==3):
                raise ValueError('invalid event offset, owner, gain or XYZ')
            name=bank.name(ev)
            row=bank.rows[name]
            local,remote,pan=LEVELS.get(ev.kind,(1.,1.4,1.))
            if bank.steam:
                # Align the global reference level. Preserve the raw Steam
                # interaural response including its frequency dependence.
                remote*=.35
                pan=0.
            if ev.kind=='draw':
                local,remote=.75,0.
            for key in [name,*row['children']]:
                data=bank.rows[key]
                clips=data['clips']
                if not clips:
                    continue
                pos,length=clips[int(ev.variant)%len(clips)]
                idx=(pos,length,int(ev.offset)+data['delay'],int(ev.owner),data['id'])
                gain=self.volume*ev.gain*data['volume']
                triggers.append((idx,(*ev.xyz,gain*local,gain*remote,pan)))
                source.append(j)
        actions=np.array(triggers,dtype=TRIGGER)
        if triggers and not np.isfinite(actions['spatial']).all():
            raise ValueError('invalid source coordinates or gain')
        pairs=np.zeros((n,count,4),np.float32)
        pairs[:,:,0]=block
        pairs[:,:,1]=1.
        if correction is not None:
            pairs[:,:,1:3]=_array(correction,(n,count,2))
        pairs[:,:,3]=bank.steam
        if source:
            pairs=np.ascontiguousarray(pairs[:,source])
        if room is not None:
            room=_array(room,(n,)).clip(0,1)
        out=np.zeros((n,2,SAMPLES),np.float32)
        if eq is not None:
            eq=_array(eq,(64,))
        self.lib.audio_render_v3(self._ptr,bank.pcm.ctypes.data,bank.pcm.shape[1],
              bank.hrtf.ctypes.data,bank.curves.ctypes.data,bank.curves.shape[1],
              ears.ctypes.data,actions.ctypes.data,len(actions),pairs.ctypes.data,
              live.ctypes.data,fresh.ctypes.data,out.ctypes.data,self._fast_tails,
              None if room is None else room.ctypes.data, None if eq is None else eq.ctypes.data)
        np.clip(out,-1.,1.,out=out)
        return out
