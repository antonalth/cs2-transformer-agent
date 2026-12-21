"""Model 7 team clips with real PCM, real demo actions and the normal replay renderer.

This source only pairs WAVs from the same match, Steam ID and tick interval.
No Opencs2 demo is assumed to have a corresponding recording.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import wave

import numpy as np
from scipy.signal import resample_poly

from .sound_events import inventory


def preceding(pcm, n):
    """44.1 kHz stereo -> history ending strictly before each 16 Hz image.

    The symmetric resampler has 10 output samples of lookahead. Include 12
    samples of causal delay to cover rounding as well. Never advance the
    recording by the two ticks used for analysis.
    """
    if pcm.ndim!=2 or pcm.shape[1]!=2 or n<1:
        raise ValueError('bad stereo clip')
    samples = (n-1)*1500
    out = np.zeros((n,2,1500),dtype='f')
    if n==1:
        return out
    y=resample_poly(pcm.astype('f')/32768,80,147,axis=0)
    if len(y)<samples:
        raise ValueError('truncated WAV')
    out[1:]=np.pad(y[:samples-12],((12,0),(0,0))).reshape(n-1,1500,2).transpose(0,2,1)
    return out


def voice(record, first, n):
    path=(Path('/ds')/record['video']).with_suffix('.wav')
    with wave.open(str(path),'rb') as f:
        if f.getparams()[:3]!=(2,2,44100):
            return None
        start=(first-record['start'])*44100//64
        count=((n-1)*4*44100+63)//64
        if start<0 or first+4*(n-1)>=record['stop'] or start+count>f.getnframes():
            return None
        if n==1:
            return np.zeros((1,2,1500),'f')
        f.setpos(start)
        x=np.frombuffer(f.readframes(count),'<i2').reshape(-1,2)
    if np.array_equal(x[:,0],x[:,1]):
        return None
    return preceding(x,n)


def recorded_clips(records, length=128):
    from demoparser2 import DemoParser
    from .replay import extract
    from .pov_data import metadata
    from .scoped_replay import calibrate
    from .rl_squad67_index import clips

    if length<8 or length>960 or length%8:
        raise ValueError('expected a multiple of eight frames')
    key=records[0]['demo']
    if any(r['demo']!=key for r in records):
        raise ValueError('mixed demos')
    path=Path('/ds/demos')/(key+'.dem')
    parser=DemoParser(str(path))
    name=parser.parse_header()['map_name']
    if name!=records[0]['map']:
        raise ValueError('recording map mismatch')
    a=extract(parser,native=True,calibrated=True)
    t,ids=a['tick'],a['steamid']
    status=metadata(path,np.broadcast_to(t[:,None],ids.shape),ids,mesh=True,character=True,viewmodel=True)
    zoom=a['zoom'][...,0]
    known=calibrate(status[...,6],zoom,a['fov'][...,0])
    status[...,7]=np.where(known,zoom,0)
    valid=a['valid'] & known[...,None]
    state=np.concatenate((a['players'].reshape(-1,90),a['smoke'].reshape(-1,16),t[:,None]),axis=1,dtype='f')
    demo=SimpleNamespace(tick=t,ids=ids,map=name,state=state,valid=valid,sha=key)
    source=(demo,a['delta64'],a['buttons64'],status)
    lookup={}
    for r in records:
        lookup.setdefault(int(r['steamid']),[]).append(r)
    for begin,end,stop,slots,_ in clips(t,a['round'],ids,a['players'],valid.all(-1)):
        if len(slots)!=5:
            continue
        for start in range(begin,end-length+1,length):
            first=int(t[start])
            count=int(valid[start:start+length,slots].all(-1).sum())
            if not count:
                continue
            pcm=[]
            for j in slots:
                n=int((a['players'][start:start+length,j,7]>0).sum())
                if n==0:
                    continue
                choices=[r for r in lookup.get(int(ids[start,j]),[]) if r['freeze']<=first<r['stop']]
                y=voice(choices[0],first,n) if len(choices)==1 else None
                if y is None:
                    break
                pcm.append(y)
            else:
                yield source,(start,start+length,stop,slots,count),np.concatenate(pcm)


def pack(source,clip,pcm):
    import torch
    from .squad69_stream import read_clip
    data=read_clip(source,clip)
    if pcm.shape!=(len(data[0]),2,1500) or not np.isfinite(pcm).all():
        raise ValueError('packed stereo differs from the active seats')
    return (*data,torch.from_numpy(pcm).pin_memory())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--steps',type=int,default=8)
    parser.add_argument('--length',type=int,default=128)
    parser.add_argument('--map',default='de_dust2')
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    def source():
        for game in inventory('train',6):
            if game[0]['map']==args.map:
                yield from recorded_clips(game,args.length)
    examples=source()
    first=next(examples)
    print('paired',first[0][0].sha,first[1],first[2].shape)
    if args.check:
        return
    import torch
    from itertools import chain,islice
    from .sound_bench import model,optimizer,manifest,Frozen,Renderer,TEAM_BUILD,ASSET,NATIVE,Online,loss7
    from .squad69_stream import generated
    from .sound_events import Live
    from .sound_cues import mode
    # Short supervised verification. Discard all updates and never advance the main job.
    with torch.cuda.stream(torch.cuda.Stream()):
        net=model(True).train()
        opt=optimizer(net)
        for g in opt.param_groups:
            g['lr']=g['peak']*.1
        _,roads,_=manifest()
        report=[]
        with Renderer(TEAM_BUILD/'libeval.so',ASSET,'de_dust2',NATIVE*5,backend='optix') as renderer:
            on=Online(Frozen(),roads,renderer)
            on.switch(args.map)
            try:
                for i,(src,clip,pcm) in enumerate(islice(chain([first],examples),args.steps)):
                    human=on.human(pack(src,clip,pcm))
                    # Check the real waveform separately from the native loss.
                    recorded=human[0][5].requires_grad_()
                    states,act,rec,y,*ticks=generated(21000+i,0,True,mode()!='legacy')
                    raw=states[:NATIVE,0]
                    botpcm=Live().clip(raw,ticks[0][:NATIVE,0] if ticks else None)
                    b=[raw,act[:NATIVE,:5],rec[:NATIVE,:5],y[:NATIVE,:5],botpcm.reshape(-1,2,1500)]
                    native=on.bot([torch.from_numpy(v.copy()).pin_memory() for v in b])
                    poses=on.native.select(on.native.scan()).transpose(0,1).contiguous()
                    opt.zero_grad(set_to_none=True)
                    loss,_=loss7(net,human,native,poses)
                    loss.backward()
                    grad=net.trunk.audio[-1].weight.grad.norm().item()
                    signal_grad=recorded.grad.norm().item()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
                    if not grad>0:
                        raise ValueError('missing stereo gradient')
                    row=dict(step=i,match=src[0].sha,tick=int(src[0].tick[clip[0]]),
                             decisions=clip[-1],loss=float(loss.detach()),audio_grad=grad,
                             recorded_pcm_grad=signal_grad)
                    print(row)
                    report.append(row)
            finally:
                on.close()
        if len(report)!=args.steps:
            raise RuntimeError('insufficient recorded clips')
        # The zero-initialized stereo projection intentionally blocks the first input gradient.
        if args.steps>1 and not any(r['recorded_pcm_grad']>0 for r in report[1:]):
            raise RuntimeError('no gradient through the human stereo branch')
        (Path('/reports')/'recorded_train.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
