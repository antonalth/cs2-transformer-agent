"""Fit small robust acoustic corrections to the training recordings only.

The mixer never needs a reference recording at inference. The filters see
source class and ray-traced geometry. Neither game state nor clean event labels
are exposed as model inputs.
"""
from functools import lru_cache
import argparse
import json
import os
from pathlib import Path
import numpy as np
from .sound_cues import weights_path

ROOT = Path('/reports')
FILE = weights_path(1)


def group(gun):
    if gun==0:
        return 0
    if gun in (6,16):
        return 1
    if gun in (2,8,23):
        return 2
    if gun in (4,5,9,10,33,34):
        return 3
    return 4


def basis(d, block, room):
    r = np.log1p(d/350.)
    return np.stack((np.ones_like(r),r,r*r,block,block*r,room,block*room),axis=-1)


def robust(x,y):
    # Unrelated events contaminate the full stereo mixes. Downweight outliers.
    w=np.ones(len(x))
    for _ in range(8):
        a=x.T*w
        beta=np.linalg.solve(a@x+np.eye(x.shape[1])*6,a@y)
        w=np.minimum(1.,2./np.maximum(1e-4,np.abs(x@beta-y)))
    return beta


def fit(name):
    from scipy.signal import firwin2, minimum_phase, freqz
    report=json.loads((ROOT/(name+'.json')).read_text())
    settings=report['settings']
    if (settings['split']!='train' or settings['mix']!='physics'
            or settings.get('hrtf','kemar')!=os.getenv('M7_HRTF','kemar')):
        raise ValueError('fit must use the training split rendered in physics mode')
    with np.load(ROOT/(name+'.npz'),allow_pickle=False) as z:
        data,geo,demos=z['events'],z['acoustic'],z['demos']
    selected=np.isfinite(geo).all(1)&(data[:,5]>-60)&(data[:,16]>-64)
    data,geo=data[selected],geo[selected]
    ref,hyp=np.split(data[:,5:],2,axis=-1)
    # Minimum-phase equalizer, identical on both ears to retain timing differences.
    centers=np.asarray([75,177,354,707,1414,2828,5657,9850])
    residual=np.median(ref[:,3:].clip(-50)-hyp[:,3:].clip(-50),axis=0)
    curve=(.63*residual).clip(-6,5)
    fir=firwin2(127,np.r_[0,centers,12000],10**(np.r_[curve[0],curve,curve[-1]]/10),fs=24000)
    eq=minimum_phase(fir)
    gain=np.abs(freqz(eq,worN=centers,fs=24000)[1])**2
    energy=10**(hyp[:,3:]/10)
    norm=np.median(energy@gain)
    eq/=np.sqrt(norm)
    shift=10*np.log10(np.maximum(1e-6,energy@gain/norm))
    family=np.array([group(int(i)) for i in data[:,1]])
    x=basis(data[:,3],geo[:,0],geo[:,1])
    pan=data[:,2]
    # Predict a gain and a signed change of interaural contrast at full pan.
    # Keep corrections bounded when source/background separation is uncertain.
    level=ref[:,0]-hyp[:,0]-shift
    diff=(ref[:,1]-hyp[:,1])*np.sign(pan)
    weights=[]
    for i in range(5):
        sel=family==i
        if sel.sum()<100:
            sel=family>0
        side=sel & (np.abs(pan)>.5)
        weights.append([robust(x[sel],level[sel]),
                        robust(x[side]*np.abs(pan[side,None]),diff[side])])
        print('family',i,'n',sel.sum(),'median dB error before',np.median(np.abs(level[sel])).round(2))
    print('training events',len(data),'band correction dB',curve.round(2))
    tmp=FILE.with_suffix('.partial')
    with tmp.open('wb') as f:
        np.savez(f,demos=demos,eq=eq.astype('f'),weights=np.asarray(weights,dtype='f'),n=len(data))
    tmp.replace(FILE)


def calibrate(name, balanced=False):
    """Refit signed ear contrast after EQ changed the spectrum seen by the HRTF."""
    settings=json.loads((ROOT/(name+'.json')).read_text())['settings']
    if (settings['split']!='train' or settings['mix']!='learned'
            or settings.get('hrtf','kemar')!=os.getenv('M7_HRTF','kemar')):
        raise ValueError("use a separate learned-mode training render")
    with np.load(ROOT/(name+'.npz'),allow_pickle=False) as z:
        data,geo,demos=z['events'],z['acoustic'],z['demos']
    with np.load(FILE,allow_pickle=False) as z:
        weights,eq,base=z['weights'],z['eq'],z['demos']
    if set(demos)&set(base):
        raise ValueError('overlapping fit data')
    shot,gun,pan,distance,lift=data[:,:5].T
    # Calibrate on strongly audible lateral events. Diffuse low-energy sound
    # carries unreliable ear sign and would drive the correction toward zero.
    selected=(lift>=6)&(np.abs(pan)>.5)&np.isfinite(geo).all(1)
    groups=np.array([group(int(i)) for i in gun])
    bias=[]
    for i in range(5):
        use=selected & (groups==i)
        if use.sum()<80:
            use=selected & (groups>0)
        error=(data[use,6]-data[use,17])/pan[use]
        gain=float(np.clip(np.median(error),-3,3))
        if balanced and i==0:
            # A half-dB margin for ambiguous steps. Score the sign as well as
            # the size of the ear difference on the calibration split.
            grid=np.linspace(-3,3,121)
            predicted=data[use,17,None]+pan[use,None]*grid
            target=data[use,6,None]
            margin=predicted*np.sign(target)
            cost=np.abs(predicted-target)+5*(margin<.5)
            gain=float(grid[cost.mean(0).argmin()])
        print('family',i,'onsets',len(error),'dB at full pan',round(gain,3))
        bias.append(gain)
    tmp=FILE.with_suffix('.partial')
    with tmp.open('wb') as f:
        np.savez(f,demos=np.r_[demos,base],eq=eq,weights=weights,bias=bias)
    tmp.replace(weights_path(3 if balanced else 2))


@lru_cache(maxsize=1)
def params(version):
    with np.load(weights_path(version),allow_pickle=False) as z:
        bias=z['bias'] if version>=2 else np.zeros(5)
        weights,eq,demos=z['weights'],z['eq'],z['demos']
    if (weights.shape!=(5,2,7) or eq.shape!=(64,) or bias.shape!=(5,)
            or not all(np.isfinite(v).all() for v in (weights,eq,bias))):
        raise ValueError('bad acoustic fit')
    # 32 unit range bins and eight enclosure/obstruction intervals. Precompute
    # once in each process to avoid per-frame regression overhead.
    x=basis(*np.meshgrid(np.arange(101)*32,np.arange(9)/8,np.arange(9)/8,indexing='ij'))
    lut=np.einsum('dbri,gji->gdbrj',x,weights)
    lut[...,0]=10**(np.clip(.85*lut[...,0],-5,6)/20)
    lut[...,1]=np.clip(.55*lut[...,1],-1.6,1.0)
    lut[...,1]+=bias[:,None,None,None]
    return lut.astype('f'),eq,set(demos)


class Correction:
    def __init__(self):
        from .sound_cues import version
        self.lut,self.eq,self.demos=params(version())

    def __call__(self,ears,sounds,block,room):
        out=np.zeros((*block.shape,2),np.float32)
        out[...,0]=1
        for j,s in enumerate(sounds):
            if s.kind not in ('step','shot'):
                continue
            g=group(s.weapon if s.kind=='shot' else 0)
            d=np.linalg.norm(ears[:,:3]-np.asarray(s.xyz,dtype='f'),axis=1)
            out[:,j,:2]=self.lut[g,np.minimum(100,np.rint(d/32).astype(int)),
                                  np.rint(block[:,j]*8).astype(int),np.rint(room*8).astype(int)]
        return out


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('name',type=str)
    parser.add_argument("--calibrate",action="store_true")
    parser.add_argument("--balanced",action="store_true")
    args=parser.parse_args()
    if not args.name.isidentifier():
        parser.error('specify a local training report name')
    if args.calibrate or args.balanced:
        calibrate(args.name, args.balanced)
    else:
        fit(args.name)
