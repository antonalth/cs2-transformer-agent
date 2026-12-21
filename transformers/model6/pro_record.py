"""Reproduce an entire evaluation batch. Tap the policy's own RGB and stereo inputs."""
import argparse
import json
import os
import time

import numpy as np
import torch

from . import pro_ppo as p
from .pro_sft_fit import Combat


@torch.no_grad()
def record(step,mode,rank,worlds):
    root=p.ROOT/'pro19'/p.ARM/'ppo_combat913'
    base=root/'benchmarks'/f'step{step}'
    state=torch.load(root/f'step{step}.pt',map_location='cpu',weights_only=True,mmap=True)
    summary=json.loads((base/'summary.json').read_text())
    ident=state['config']['identity']
    assert state['step']==summary['step']==step and state['counts']==summary['counts']
    assert ident['movement']['kind']=='sticky50' and ident['combat']['mode']=='both'
    assert os.getenv('M7_HRTF')=='steam' and os.getenv('M7_SOUND')=='balanced'
    net=p.build(p.ARM,ident['seed'])
    net.combat=Combat(net.body,True)
    net.load_state_dict(state['net'],strict=True)
    net.cuda().eval()
    bank=p.feed.load_scenes()
    hud=p.feed.TeamHUD('cuda')
    vision=p.feed.encoder(p.feed.VISION)
    with np.load(base/'sticky50'/f'{mode}-{rank}.npz') as f:
        seed,ref,start=int(f['seed']),f['trace'],f['initial']
    n,seats,frames,_=ref.shape
    assert len(set(worlds))==len(worlds) and min(worlds)>=0 and max(worlds)<n
    out=root/'recordings'/str(step)
    out.mkdir(exist_ok=True,parents=True)
    selected={}
    for w in worlds:
        folder=out/f'{mode}-{rank}-{w}'
        folder.mkdir(exist_ok=True)
        end=int(np.flatnonzero(ref[w,0,:,13])[0]+1)
        selected[w]=(folder,np.lib.format.open_memmap(folder/'rgb.npy',mode='w+',dtype='u1',
                      shape=(end,seats,240,320,3)),np.empty((end,seats,2,1500),'f'),
                      np.empty((end,seats,4,11),'f'))
    tick=0
    begin=time.monotonic()
    ids=torch.tensor([w*seats+j for w in worlds for j in range(seats)],device='cuda')
    with p.feed.Renderer(p.feed.TEAM_BUILD/'libeval.so',p.feed.ASSET,'de_dust2',30,backend='optix') as r:
        env=p.worlds(r,bank,'round' if mode in ('full','late') else mode,n)
        eye=p.SharedCamera(env,net,vision)
        def tap(action,aux):
            nonlocal tick
            if tick%320==0:
                print(mode,step,tick,'of',frames,'elapsed',round(time.monotonic()-begin,1),
                      'reserved GB',round(torch.cuda.max_memory_reserved()/1e9,2),flush=True)
            if any(tick<len(v[1]) for v in selected.values()):
                rg,pcm,u=[x.index_select(0,ids).unflatten(0,(len(worlds),seats)).cpu().numpy()
                          for x in (eye.rgb,eye.pcm,action)]
                for i,(_,a,b,c) in enumerate(selected.values()):
                    if tick<len(a):
                        a[tick],b[tick],c[tick]=rg[i],pcm[i],u[i]
            tick+=1
        try:
            trace,initial,_=p.collect(env,eye,net,None,hud,mode,seed,False,evaluate=True,
                                      sticky50=True,observer=tap)
            np.testing.assert_array_equal(initial.cpu().numpy(),start)
            trace=trace.cpu().numpy()
            np.testing.assert_array_equal(trace,ref)
            assert tick==frames
            for w,(folder,rgb,pcm,u) in selected.items():
                rgb.flush()
                length=len(rgb)
                part=trace[w,:,:length].transpose(1,0,2)
                np.testing.assert_array_equal(part[:,:,5:7],u[:,:,0,2:4])
                np.testing.assert_array_equal(part[:,:,18],u[:,:,:,9].max(-1))
                assert np.isfinite(pcm).all() and np.any(pcm)
                np.savez(folder/'input.npz',audio=pcm,actions=u,trace=part,
                         seed=seed,step=step,seen=summary['seen'],world=w,rank=rank)
                print('matched',folder,length,part[:,:,10:12].sum(0).tolist(),flush=True)
        finally:
            eye.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step',type=int)
    parser.add_argument('mode',choices=('ffa','tdm','full','late'))
    parser.add_argument('rank',type=int,choices=range(4))
    parser.add_argument('worlds',nargs='+',type=int)
    args=parser.parse_args()
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(.16)
    with torch.cuda.stream(torch.cuda.Stream()):
        record(**vars(args))
