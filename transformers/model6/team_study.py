"""Matched sensory ablations. The full training schedule uses live rendering."""
import json
import os
import random
import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from . import quick_team as qt
from . import squad69_stream as feed
from .rl_squad67_index import inspect
from .sound_events import Scene, Live, replay_events

ROOT = qt.OUT/'study19'
CACHE = ROOT/'examples'
SPLITS = dict(dev=(12,8), test=(12,8), train=(192,16))
T = feed.NATIVE
SEED = 191219

def folders():
    rows = json.loads(feed.INDEX.read_bytes())
    grouped = {}
    seen = set()
    for split,(demos,_) in SPLITS.items():
        subset = [r for r in rows if r['split']==split and r['map']=='de_dust2']
        random.Random(SEED).shuffle(subset)
        assert len(subset)>=demos,(split,len(subset))
        grouped[split] = subset[:demos]
        ids = {x['series'] for x in grouped[split]}
        assert not ids & seen
        seen |= ids
    return grouped

def examples(demo,r,per):
    rng = random.Random(SEED+int(demo.sha[:8],16))
    # Prefer different rounds. Never overlap within a team clip.
    windows = []
    for lo,hi,stop,seats,_ in r['clips']:
        if len(seats)!=5 or hi-lo<T:
            continue
        start = lo+rng.randrange(min(hi-lo+1,T))
        choices = []
        for t in range(start,hi-T+1,T):
            valid = int(demo.valid[t:t+T,seats].all(-1).sum())
            if valid>=144:
                choices.append((t,t+T,stop,seats,valid))
        rng.shuffle(choices)
        if choices:
            windows.append(choices)
    rng.shuffle(windows)
    clips = [w[i] for i in range(max(map(len,windows))) for w in windows if len(w)>i]
    assert len(clips)>=per,(demo.sha,len(clips))
    return clips[:per]

@torch.no_grad()
def prepare(rank):
    CACHE.mkdir(exist_ok=True,parents=True)
    pools = folders()
    front = feed.Frozen()
    start = time.monotonic()
    roads = json.loads((feed.ROOT/'index.json').read_bytes())['roads']
    with feed.Renderer(feed.TEAM_BUILD/'libeval.so',feed.ASSET,'de_dust2',T*5,backend='optix') as renderer:
        on = feed.Online(front,roads,renderer)
        on.switch('de_dust2')
        try:
            for split,rows in pools.items():
                per = SPLITS[split][1]
                for d in range(rank,len(rows),4):
                    if all((CACHE/f'{split}{d*per+j}.pt').exists() for j in range(per)):
                        continue
                    if shutil.disk_usage(CACHE).free<500*1024**3:
                        raise RuntimeError('disk reserve reached')
                    r,_ = inspect(rows[d])
                    source = feed.load_replay(r,0)
                    demo = source[0]
                    table = replay_events(demo.sha,True)
                    for j,clip in enumerate(examples(demo,r,per)):
                        k = d*per+j
                        path = CACHE/f'{split}{k}.pt'
                        if path.exists():
                            continue
                        seed = 19300000+k+dict(train=0,dev=100000,test=200000)[split]
                        h = feed.read_clip(source,clip)
                        pcm = Scene(demo.map,seed=seed).replay(demo,clip,source[3],table=table)
                        hz = on.human((*h,torch.from_numpy(pcm)))
                        human = qt.pack(hz,hz[-1])
                        states,a,rec,ticks = qt.samples(1,T,seed,bool(k%2),seats=5,sound=True)
                        truth = qt.annotations(states,rec,seats=5)
                        sound = Live(seed=seed).clip(states[:,0],ticks[:,0]).reshape(-1,2,1500)
                        bz = on.bot([torch.from_numpy(z.copy()) for z in (states[:,0],a,rec,truth,sound)])
                        pose = on.native.select(on.native.scan()).transpose(0,1).contiguous()
                        native = qt.pack(bz,F.pad(pose,(0,0,0,36)),bz[-1])
                        qt.store(path,dict(human=human,native=native,sha=demo.sha,frame=clip[0],
                                           seats=clip[3],series=r['series'],seed=seed))
                    print(rank,split,d,round(time.monotonic()-start,1),flush=True)
        finally:
            on.close()

if __name__=='__main__':
    import sys
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    qt.CACHE = CACHE
    with torch.cuda.stream(torch.cuda.Stream()):
        if sys.argv[1]=='prepare':
            prepare(rank)
        else:
            from .team_study_run import main
            main(rank)
