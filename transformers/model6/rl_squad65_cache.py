"""Cache synchronized Dust II team observations with the frozen 6.4 frontend."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from .executor_data import ASSET, BUILD, BITS, Display, Renderer, WORK, write
from .fast import capture
from .mixed import view_status
from .seven import load_replay
from .single_live import Eyes
from .squad65_hud import TeamHUD
from .student_data import split_status

LENGTH, FUTURE, BATCH = 512, 480, 64


def samples(row, limit):
    demo, mouse, keys, status = load_replay(row, 0)
    players = demo.state[:,:90].reshape(-1,10,9)
    boundary = ((np.diff(demo.tick)!=4) | (np.diff(demo.round)!=0)
                | (demo.ids[1:]!=demo.ids[:-1]).any(1))
    cuts = np.r_[0, np.flatnonzero(boundary)+1, len(players)]
    rng = np.random.default_rng(int(demo.sha[:16],16))
    choices = [(a,b,side) for a,b in zip(cuts[:-1],cuts[1:]) if b-a>=LENGTH for side in (2,3)]
    result = []
    for j in rng.permutation(len(choices)):
        a,b,side = choices[j]
        start = rng.integers(a,b-LENGTH+1)
        slots = np.flatnonzero(players[start,:,6]==side)
        if not len(slots):
            continue
        end = min(start+LENGTH+FUTURE,b)
        seq = players[start:end,slots]
        # No respawns in the demonstration rounds. Disallow subsequent side changes.
        if (len(slots)>5 or ((seq[...,6]!=side)&(seq[...,7]>0)).any()
                or (np.diff((seq[...,7]>0).astype(int),axis=0)>0).any()):
            continue
        pose = np.zeros((5,LENGTH+FUTURE,9), np.float32)
        pose[:len(slots),:end-start] = seq.transpose(1,0,2)
        live = pose[:,:LENGTH,7]>0
        rows = np.arange(start,start+LENGTH)
        ids = np.pad(slots,(0,5-len(slots)))[:,None]
        valid = demo.valid[rows,ids].all(-1) & live
        if not valid.any():
            continue
        # The renderer needs a real POV even in the unused tail of a partial block.
        rr,ss = np.where(live,rows,start),np.where(live,ids,slots[0])
        scene = np.concatenate((demo.state[rr],ss[...,None]),-1,dtype=np.float32)
        hud = view_status(status,rr.ravel(),ss.ravel()).reshape(5,LENGTH,-1)
        bits = ((keys[rows,ids,...,None] >> np.asarray(BITS,np.uint64))&1).astype(np.int32)
        axes = bits[...,:4:2] + 2*bits[...,1:4:2]
        action = np.concatenate((mouse[rows,ids],axes,bits[...,4:]),-1,dtype=np.float32)
        action[~valid] = 0
        if not np.isfinite(action).all():
            raise ValueError('invalid label')
        meta = [row['series'],row['sha'],int(demo.round[start]),int(demo.tick[start]),side]
        result.append((scene,hud,pose,action,valid,meta))
        if len(result)==limit:
            break
    return result


class Features:
    def __init__(self,r):
        self.r = r
        self.display = Display(r,WORK,mesh=True)
        self.hud = TeamHUD('cuda')
        self.rgb = torch.zeros(BATCH,240,320,3,dtype=torch.uint8,device='cuda')
        self.state = torch.zeros(BATCH,108,device='cuda')
        eye = Eyes(SimpleNamespace(n=BATCH,rgb=self.rgb))

        def step():
            self.hud(self.rgb,self.state[:,:90].reshape(-1,10,9),self.state[:,107].long())
            patches = eye.encoder(self.rgb).bfloat16()
            flow = eye.motion.clip(self.rgb).view(-1,16,440)
            flow[:,0].zero_()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                h = eye.net.observe(patches.view(-1,16,300,384),None,None,motion=flow)
            local,_ = eye.local_features(patches)
            return torch.cat((h.reshape(BATCH,512),local),-1).bfloat16()

        self.eye = eye
        for _ in range(4):
            step()
        self.encode = capture(step)

    def __call__(self, sample):
        scene,hud,pose,action,valid,meta = sample
        out = torch.zeros(5*LENGTH,519,device='cuda',dtype=torch.bfloat16)
        scene,hud = (torch.from_numpy(a).flatten(0,1).contiguous().cuda() for a in (scene,hud))
        for i in np.flatnonzero((pose[:,:LENGTH,7]>0).reshape(-1,BATCH).any(1)):
            part = slice(i*BATCH,(i+1)*BATCH)
            extra,items = split_status(hud[part])
            self.state.copy_(scene[part])
            rgb = self.r(self.state,sequence=BATCH,items=items)
            self.rgb.copy_(self.display(rgb,extra=extra))
            out[part].copy_(self.encode())
        return out.view(5,LENGTH,519),torch.from_numpy(pose),torch.from_numpy(action),torch.from_numpy(valid),meta


@torch.no_grad()
def cache(root,rank,args):
    root.mkdir(exist_ok=True)
    records = json.loads(Path('/seven/index.json').read_text())
    seen = set()
    start = time.monotonic()
    with Renderer(BUILD/'libm6render.so',ASSET,'de_dust2',BATCH,backend='optix') as r:
        encoder = Features(r)
        for split in ('dev','test','train'):
            rows = [a for a in records if a['map']=='de_dust2' and a['split']==split]
            series = {a['series'] for a in rows}
            if series & seen:
                raise ValueError('split leakage')
            seen.update(series)
            rows = rows[rank::4][:args.limit]
            target = root/f'{split}{rank}.pt'
            if target.exists():
                raise FileExistsError(target)
            items = []
            with ThreadPoolExecutor(3) as pool:
                for i in range(0,len(rows),6):
                    for clips in pool.map(lambda row:samples(row,args.clips),rows[i:i+6]):
                        for sample in clips:
                            items.append(encoder(sample))
                    torch.cuda.synchronize()
                    print(rank,split,i,len(items),round(time.monotonic()-start,1),flush=True)
            data = {k:torch.stack(v).cpu() if k!='meta' else list(v)
                    for k,v in zip(('features','pose','action','valid','meta'),zip(*items))}
            if not items or not torch.isfinite(data['features'].float()).all():
                raise ValueError('missing or nonfinite features')
            write(target,data)
            print('saved',target,int(data['valid'].sum()),flush=True)
            del data,items


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--clips',type=int,default=6)
    p.add_argument('--limit',type=int)
    args = p.parse_args()
    if not args.name.isidentifier() or args.clips<1:
        p.error('invalid cache settings')
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    with torch.cuda.stream(torch.cuda.Stream()):
        cache(Path('/out')/args.name,rank,args)
