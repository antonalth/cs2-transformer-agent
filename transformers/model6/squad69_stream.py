"""On-demand rendering of complete synchronized team clips and fresh native examples."""
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from .executor_data import ASSET, BUILD, BITS, Display, Renderer, VISION, WORK
from .fast import capture
from .mixed import view_status
from .motion import Motion
from .rl_dm_examples import samples, annotations
from .rl_squad67_index import ROOT, INDEX, MAX_T
from .round_env import load_scenes
from .seven import load_replay
from .squad65_hud import TeamHUD
from .squad67 import FUTURE
from .student_data import encoder, split_status
from .team_env import TEAM_BUILD, TeamWorlds

WORLD = 4
RENDER = 128
NATIVE = 64
SEED = 6901


def manifest():
    # The index contains clip boundaries, label counts and map outlines only.
    raw = (ROOT/'index.json').read_bytes()
    source = INDEX.read_bytes()
    index = json.loads(raw)
    if index['digest'] != hashlib.sha256(source).hexdigest():
        raise ValueError('stale seven-map index')
    inventory = json.loads(source)
    rows = {r['sha']:r for r in index['items'] if r['split']=='train'}
    expected = {r['sha']:r['frames'] for r in inventory if r['split']=='train'}
    held = {r['series'] for r in inventory if r['split']!='train'}
    if held & {r['series'] for r in rows.values()} or len(index['roads'])!=7:
        raise ValueError('check holdout split and map coverage')
    if {sha:sum(c[-1] for c in r['clips']) for sha,r in rows.items()}!=expected:
        raise ValueError('indexed labels differ from the original split')
    for sha,r in rows.items():
        if not (Path('/archive/scenes')/r['file']).is_file() or not (Path('/seven/native')/(sha+'.npz')).is_file():
            raise FileNotFoundError(sha)
    for name in index['roads']:
        if not asset(name).is_file():
            raise FileNotFoundError(name)
    return rows,index['roads'],hashlib.sha256(raw).hexdigest()


def asset(name):
    return ASSET if name=='de_dust2' else Path('/seven/maps')/name/(name+'.cs2map')


def schedule(rows,smoke=False):
    """Shuffle small map blocks, then match the amount of live work across ranks."""
    rng = random.Random(SEED)
    bymap = defaultdict(list)
    for sha,r in rows.items():
        bymap[r['map']].append(sha)
    blocks = []
    for name,ids in sorted(bymap.items()):
        rng.shuffle(ids)
        blocks.extend((name,ids[i:i+6]) for i in range(0,len(ids),6))
    rng.shuffle(blocks)
    plan = []
    tested = set()
    for name,group in blocks:
        if smoke and name in tested:
            continue
        tested.add(name)
        clips = [(sha,c) for sha in group for c in rows[sha]['clips']]
        rng.shuffle(clips)
        clips.sort(key=lambda pair:pair[1][-1])
        chunks = [clips[i:i+WORLD] for i in range(0,len(clips),WORLD)]
        if smoke:
            chunks = [chunks[-2],chunks[0]] if len(tested)==1 else [chunks[len(chunks)//2]]
        else:
            rng.shuffle(chunks)
        for group in chunks:
            rng.shuffle(group)
            plan.append((name,group))
    if not smoke and sum(c[-1] for _,g in plan for _,c in g)!=sum(r['frames'] for r in rows.values()):
        raise RuntimeError('incomplete schedule')
    return plan


def read_clip(source,clip):
    demo,mouse,keys,status = source
    start,end,stop,slots,n = clip
    length = end-start
    t = 8*((length+7)//8)
    if not 0 < length <= MAX_T or len(slots)>5:
        raise ValueError('bad clip geometry')
    pose = np.zeros((5,t+FUTURE,9),np.float32)
    seq = demo.state[start:min(stop,end+FUTURE),:90].reshape(-1,10,9)[:,slots]
    pose[:len(slots),:len(seq)] = seq.transpose(1,0,2)
    live = pose[:,:t,7]>0
    live[:,length:] = False
    valid = np.zeros_like(live)
    valid[:len(slots),:length] = demo.valid[start:end,slots].all(-1).T
    if valid.sum()!=n or (valid & ~live).any():
        raise RuntimeError('demo validity changed')
    seat,frame = np.where(live)
    ids = np.asarray(slots)[seat]
    times = start+frame
    scene = np.concatenate((demo.state[times],ids[:,None]),axis=1,dtype=np.float32)
    hud = view_status(status,times,ids)
    flags = ((keys[times,ids,...,None]>>np.asarray(BITS,np.uint64))&1).astype(np.int32)
    axes = flags[...,:4:2]+2*flags[...,1:4:2]
    action = np.zeros((5,t,4,11),np.float32)
    action[seat,frame] = np.concatenate((mouse[times,ids],axes,flags[...,4:]),-1)
    action[~valid] = 0.
    if not np.isfinite(action).all():
        raise ValueError('invalid label')
    return tuple(torch.from_numpy(x).pin_memory() for x in
                 (scene,hud,seat*t+frame,live,valid,action,pose))


def generated(block,rank,smoke,sound=False,vision_only=False):
    # A deterministic, never-repeated simulator seed per rank and collection.
    seed = 6900000+WORLD*block+rank
    w = 2 if smoke else 16
    t = 4*NATIVE if smoke else 8*NATIVE
    states,a,rec,*ticks = samples(w,t,seed,bool((block+rank)%2),seats=5,sound=sound)
    if vision_only:
        # Keep only environment states and life boundaries. Do not copy
        # controls, targets, trajectories, or sound across the loader boundary.
        return states,rec[...,4].astype(bool)
    y = annotations(states,rec,seats=5)
    return (states,a,rec,y,*ticks)


def stream(rows,plan,first,rank,smoke,*,native_offset=0,stereo=False,vision_only=False):
    @lru_cache(maxsize=7)
    def replay(sha):
        return load_replay(rows[sha],0)

    def human(group):
        sha,clip = group[rank%len(group)]
        source = replay(sha)
        data = read_clip(source,clip)
        if stereo:
            from .sound_events import Scene
            pcm = Scene(source[0].map,seed=int(sha[:8],16)+clip[0]).replay(source[0],clip,source[3])
            data += (torch.from_numpy(pcm).pin_memory(),)
        return data

    from .sound_cues import mode
    audio_ticks = stereo and not vision_only and mode()!="legacy"
    per = 8 if smoke else 128
    with ThreadPoolExecutor(1) as demos, ThreadPoolExecutor(1) as bots:
        todo = deque()
        nxt = first
        pending = bots.submit(generated,native_offset+first//per,rank,smoke,audio_ticks,vision_only)
        for step in range(first,len(plan)):
            while len(todo)<2 and nxt<len(plan):
                todo.append(demos.submit(human,plan[nxt][1]))
                nxt += 1
            if step==first or step%per==0:
                if vision_only:
                    states,ends = pending.result()
                else:
                    states,a,rec,y,*ticks = pending.result()
                if (step//per+1)*per<len(plan):
                    pending = bots.submit(generated,native_offset+step//per+1,rank,smoke,audio_ticks,vision_only)
            w = states.shape[1]
            j = (step%per)%w
            i = (step%per)//w*NATIVE
            times = slice(i,i+NATIVE)
            seats = slice(5*j,5*(j+1))
            if vision_only:
                yield todo.popleft().result(),tuple(torch.from_numpy(u.copy()).pin_memory()
                    for u in (states[times,j],ends[times,seats]))
                continue
            native = [states[times,j],a[times,seats],rec[times,seats],y[times,seats]]
            if stereo:
                from .sound_events import Live
                native.append(Live(seed=step).clip(native[0],ticks[0][times,j] if ticks else None).reshape(-1,2,1500))
            yield todo.popleft().result(),[torch.from_numpy(u.copy()).pin_memory() for u in native]
    replay.cache_clear()


class Frozen:
    """Only keep the current team's images, frozen patches and screen motion on device."""
    def __init__(self,batch=RENDER):
        self.vision = encoder(VISION)
        self.motion = Motion('cuda',grid=True)
        self.buffer = torch.zeros(batch,240,320,3,dtype=torch.uint8,device='cuda')
        def step():
            return self.vision(self.buffer).bfloat16()
        for _ in range(3):
            step()
        self.graph = capture(step)

    @torch.no_grad()
    def features(self,rgb,fresh):
        patches = torch.empty(len(rgb),300,384,device='cuda',dtype=torch.bfloat16)
        flow = []
        for i in range(0,len(rgb),len(self.buffer)):
            x = rgb[i:i+len(self.buffer)]
            self.buffer[:len(x)].copy_(x)
            patches[i:i+len(x)].copy_(self.graph()[:len(x)])
            begin = max(i-1,0)
            flow.append(self.motion.clip(rgb[begin:i+len(x)])[i-begin:])
        return patches,torch.cat(flow).masked_fill_(fresh[:,None],0.)


class Online:
    def __init__(self,front,roads,renderer,*,labels=None):
        self.labels = labels
        self.front,self.roads = front,roads
        self.hud,self.dust = TeamHUD('cuda'),TeamHUD('cuda')
        self.name,self.render = None,None
        if renderer is None:
            assert labels is None
            return  # Human rehearsal only
        self.native = TeamWorlds(renderer,load_scenes(),NATIVE,dm=True,seats=5,
                                 spacing=600,reaction=44,inplace=True,
                                 training_library=labels.sim if labels else None)
        if labels:
            labels.bind(self.native.renderer,"native")

    def close(self):
        if self.render is not None:
            self.render.__exit__(None,None,None)
            self.render = None
            self.display = None
            self.name = None

    def switch(self,name):
        if name!=self.name:
            self.close()
            torch.cuda.empty_cache()
            library = self.labels.replay if self.labels else BUILD/'libm6render.so'
            self.render = Renderer(library,asset(name),name,RENDER,backend='optix')
            if self.labels:
                self.labels.bind(self.render,"human")
            self.display = Display(self.render,WORK,mesh=True)
            self.name = name
            if name=='de_dust2':
                self.hud.radar.copy_(self.dust.radar)
            else:
                radar = np.asarray(self.roads[name]).reshape(48,48).T[::-1]
                self.hud.radar.copy_(torch.tensor(np.where(radar,88,23),device='cuda',dtype=torch.uint8)[...,None])

    @torch.no_grad()
    def human(self,data,*,render_batch=RENDER):
        scene,hud,idx,live,valid,action,pose,*audio = (x.cuda(non_blocking=True) for x in data)
        rgb = torch.empty(len(scene),240,320,3,device='cuda',dtype=torch.uint8)
        truth = []
        if render_batch!=RENDER:
            # PPO keeps a live game on the GPU alongside this renderer. Retain
            # the preceding frame for velocity at the extra tile boundaries.
            if self.labels or render_batch<=0 or RENDER%render_batch:
                raise ValueError('invalid rehearsal render batch')
        for i in range(0,len(scene),render_batch):
            begin = i-int(i%RENDER!=0)
            s = scene[begin:i+render_batch]
            extra,items = split_status(hud[begin:i+render_batch])
            hits = self.labels.human[:len(s)] if self.labels else None
            pixels = self.display(self.render(s,sequence=len(s),items=items),extra=extra,hits=hits)
            self.hud(pixels,s[:,:90].reshape(-1,10,9),s[:,107].long(),hits)
            if self.labels:
                truth.append(self.labels.collect(self.render,hits))
                if self.labels.audit:
                    self.labels.verify(self.render,hits,truth[-1],s,items)
            rgb[i:i+render_batch].copy_(pixels[i-begin:])
        fresh = torch.zeros_like(live)
        fresh[:,0] = True
        if self.labels:
            fresh[:,1:] = live[:,1:] & ~live[:,:-1]
        cut = fresh.flatten()[idx]
        patches,motion = self.front.features(rgb,cut)
        batch = (rgb,patches,motion,cut,idx,*audio,live,fresh),valid,action,pose
        return (*batch,torch.cat(truth)) if self.labels else batch

    @torch.no_grad()
    def bot(self,data):
        env = self.native
        states,a,rec,y,*audio = (x.cuda(non_blocking=True) for x in data)
        if states.shape!=env.worlds.shape:
            raise RuntimeError('native layout mismatch')
        env.worlds.copy_(states)
        env.project()
        rows = env.scan()
        rgb = env.view()
        self.dust(rgb,rows[:,:10].repeat_interleave(5,0),env.ids().flatten())
        rgb = rgb.view(NATIVE,5,240,320,3).transpose(0,1).contiguous().flatten(0,1)
        fresh = rec[...,4].T.bool().roll(1,1)
        fresh[:,0] = True
        patches,motion = self.front.features(rgb,fresh.flatten())
        return (rgb,patches,motion,fresh.flatten(),None,*audio,torch.ones_like(fresh),fresh),rec[...,5].T,a.transpose(0,1),y.transpose(0,1)
