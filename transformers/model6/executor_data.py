"""Model 6.2. Cache one-second causal visual features and independent demo labels."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
import torch

from .data import BITS
from .fast import capture
from .handover_evaluate import ASSET, BUILD, MODEL, VISION, WORK, Display, Renderer, load
from .mixed import view_status
from .motion import Motion
from .plan import pack
from .policy import labels
from .seven import load_replay
from .student_data import encoder, split_status

STEPS, CONTEXT, CADENCE, FUTURE = 64, 16, 8, 64
SPLITS = ('train','dev','test')


def backbone():
    model = load(MODEL).eval().requires_grad_(False)
    model.c = replace(model.c, context=CONTEXT)
    return model


def cohorts(slow=False):
    index = {x['sha']:x for x in json.loads(Path('/seven/index.json').read_text())}
    seen = set()
    for split, count in zip(SPLITS, (128,32,32)):
        with np.load(f'/out/dm_style_v1_{split}.npz') as raw:
            rows = [index[str(k)] for k in raw['demos'][:count]]
        if slow:
            # Use every training series, and reserve fresh matched starts
            # with a four-second prefill outside the executor evaluation set.
            reserved = set() if split=='train' else {r['series'] for r in rows}
            rows = sorted((r for r in index.values() if r['map']=='de_dust2' and
                           r['split']==split and r['series'] not in reserved), key=lambda r:r['sha'])
            count = 255 if split=='train' else 26
            rows = rows[:count]
        series = {r['series'] for r in rows}
        if (len(rows)!=count or seen & series or
                any(r['map']!='de_dust2' or r['split']!=split for r in rows)):
            raise ValueError(f'bad Dust II {split} split')
        seen |= series
        yield split, rows


def clips(record, count, frames=STEPS, anchor=0, allow_empty=False):
    demo, mouse, keys, status = load_replay(record,0)
    # One previous pose for the initial velocity, then a clip of
    # actions and enough lookahead for a 4 s plan at the last 2 Hz refresh.
    width = frames-CADENCE+FUTURE+2
    p = demo.state[:,:90].reshape(-1,10,9)
    starts = demo.windows(width)
    rng = np.random.default_rng(int(demo.sha[:16],16)^6201)
    rng.shuffle(starts)
    taken = 0
    for start, slot in starts:
        state = p[start:start+width,slot]
        if (state[anchor+1,8] or (state[:,7]<=0).any() or np.any(state[:,6]!=state[0,6])
                or np.any(np.linalg.norm(np.diff(state[:,:2],axis=0),axis=-1)>32)):
            continue
        i = start+1
        ix = np.arange(i,i+frames)
        inputs = torch.from_numpy(((keys[ix,slot,:,None]>>np.asarray(BITS,np.uint64))&1).astype(bool))
        raw = torch.from_numpy(mouse[ix,slot])
        a = torch.cat((raw,pack(labels(raw,inputs))[...,2:]),-1)
        if not torch.isfinite(a).all():
            raise ValueError('bad action')
        yield (demo.pack(ix,np.full_like(ix,slot)), torch.from_numpy(view_status(status,ix,slot)),
               a, torch.from_numpy(state[1:,:5].copy()), torch.from_numpy(state[anchor:anchor+2,:9].copy()),
               [int(demo.tick[i]),int(demo.round[i]),int(slot)])
        taken += 1
        if taken==count:
            return
    if not taken and not allow_empty:
        raise ValueError(f'no continuous clips in {demo.sha}')


class FrozenVision:
    def __init__(self):
        vision = encoder(VISION)
        net = backbone()
        motion = Motion('cuda',grid=True)
        self.rgb = torch.zeros(STEPS,240,320,3,dtype=torch.uint8,device='cuda')

        def step():
            patches = vision(self.rgb).bfloat16().view(-1,CONTEXT,300,384)
            flow = motion.clip(self.rgb).view(-1,CONTEXT,440)
            flow[:,0].zero_()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                return net.observe(patches,None,None,motion=flow).reshape(STEPS,-1).bfloat16()

        for _ in range(4):
            step()
        self.encode = capture(step)
        self.keep = net,vision,motion

    def __call__(self, render, display, scene, hud):
        status, items = split_status(hud.cuda())
        rgb = render(scene.cuda(),sequence=STEPS,items=items)
        self.rgb.copy_(display(rgb,extra=status))
        return self.encode().clone()


def write(path, data):
    tmp = path.with_suffix('.partial')
    torch.save(data,tmp)
    tmp.replace(path)


@torch.no_grad()
def cache(root, gpu, smoke, slow=False, long_history=False,roam=False):
    torch.manual_seed(6201)
    vis = FrozenVision()
    with Renderer(BUILD/'libm6render.so',ASSET,'de_dust2',STEPS,backend='optix') as r:
        display = Display(r,WORK,mesh=True)
        for split, records in cohorts(slow):
            dest = root/f'{split}{gpu}.pt'
            rows = records[gpu::4]
            if smoke:
                rows = rows[:1]
            limit = 8 if smoke else ((96 if slow else 128) if split=='train' else 16)
            frames = 2*STEPS if slow else STEPS
            anchor = STEPS if slow and split!='train' else 0
            if long_history:
                # Reserve the last four seconds for a live handover after
                # exactly 60 seconds of uninterrupted POV history.
                frames = 16*STEPS
                anchor = frames-STEPS if split!='train' else 0
                limit = 1 if smoke else (12 if split=='train' else 8)
                if roam:
                    anchor = frames-20*16 if split!='train' else 0
                    limit = 1 if smoke else (32 if split=='train' else 8)
            start = time.monotonic()
            data, names = [], []
            with ThreadPoolExecutor(2) as pool:
                for record, samples in zip(rows,pool.map(lambda row:list(clips(row,limit,frames,anchor,long_history)),rows)):
                    if not samples:
                        print('skipping empty long series',record['sha'])
                    for scene, hud, action, pose, init, info in samples:
                        h = torch.cat([vis(r,display,s,d) for s,d in
                                       zip(scene.split(STEPS),hud.split(STEPS))])
                        data.append((h, action, pose, init))
                        names.append([record['series'],record['sha'],*info])
                    print(split, gpu, len(data), 'clips',round(time.monotonic()-start,1),'seconds')
            fields = ('h','action','pose','init')
            out = {k:torch.stack(v).cpu() for k,v in zip(fields,zip(*data))}
            if not torch.isfinite(out['h']).all():
                raise RuntimeError('invalid visual features')
            write(dest,dict(**out, names=names))
            print('saved',dest,len(data),out['h'].shape)


def read(root, split, device='cuda', smoke=False):
    paths = sorted(root.glob(f'{split}[0-3].pt'))
    if len(paths)!=(1 if smoke else 4):
        raise ValueError('incomplete shards')
    shards = [torch.load(p,map_location='cpu',weights_only=True,mmap=True) for p in paths]
    names = sum((x['names'] for x in shards),[])
    if len({tuple(n) for n in names})!=len(names):
        raise ValueError('repeated anchors')
    return {k:torch.cat([s[k] for s in shards]).to(device) for k in ('h','action','pose','init')} | {'names':names}
