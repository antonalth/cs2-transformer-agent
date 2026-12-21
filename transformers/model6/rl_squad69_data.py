"""Fresh synchronized RGB, stock DINOv3 and motion only. No CS weights."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from .executor_data import ASSET, BUILD, Display, Renderer, VISION, WORK, write
from .motion import Motion
from .rl_dm_examples import samples, annotations
from .rl_squad65_cache import samples as human_samples
from .round_env import load_scenes
from .squad65_hud import TeamHUD
from .student_data import encoder, split_status
from .team_env import TEAM_BUILD, TeamWorlds

T = 32
TAIL = 240
ROOT = Path('/out/squad69')


def pack(rgb, action, pose, ticks, fresh, labels, live, source, vision, motion):
    # All tensors at this point are [5,32,...]. No optical flow across life boundaries.
    pixels = rgb.flatten(0, 1)
    flow = motion.clip(pixels).view(5, T, -1)
    flow.masked_fill_(fresh[..., None], 0.)
    patches = vision(pixels).bfloat16().view(5, T, 300, 384)
    return dict(rgb=rgb.cpu(), patches=patches.cpu(), motion=flow.cpu(), pose=pose.cpu(),
                ticks=ticks.cpu(), fresh=fresh.cpu(), live=live.cpu(), action=action.cpu(),
                labels=labels.cpu(), source=source)


def human(rows, limit, vision, motion, hud):
    with Renderer(BUILD/'libm6render.so', ASSET, 'de_dust2', 5*T, backend='optix') as r:
        display = Display(r, WORK, mesh=True)
        for row in rows:
            for scene, status, pose, action, valid, meta in human_samples(row, limit):
                rng = np.random.default_rng(int(row['sha'][:12],16)+meta[3]+meta[4])
                choices = np.flatnonzero(valid.reshape(5,-1,T).sum((0,2)) >= 2*T)
                if not len(choices):
                    continue
                begin = int(rng.choice(choices))*T
                sub = slice(begin,begin+T)
                state, ui = (torch.from_numpy(a[:,sub].copy()).flatten(0,1).cuda() for a in (scene,status))
                extra, items = split_status(ui)
                rgb = display(r(state, sequence=len(state), items=items), extra=extra)
                hud(rgb,state[:,:90].reshape(-1,10,9),state[:,107].long())
                p = torch.from_numpy(pose[:,begin:begin+T+TAIL].copy())
                live = p[:,:T,7] > 0
                rgb = rgb.view(5,T,240,320,3).masked_fill(~live.cuda()[...,None,None,None],0)
                fresh = ~live.cuda()
                fresh[:,0] = True
                yield pack(rgb,torch.from_numpy(action[:,sub].copy()),p,
                           torch.from_numpy(valid[:,sub].copy()).long()*4,fresh,
                           torch.zeros(5,T,5,4),live,meta+[begin],vision,motion)


def native(seed, worlds, steps, perturb, vision, motion, hud):
    states, actions, records = samples(worlds,steps,seed,perturb,seats=5)
    labels = annotations(states,records,seats=5)
    n = 8
    with Renderer(TEAM_BUILD/'libeval.so',ASSET,'de_dust2',5*n,backend='optix') as r:
        env = TeamWorlds(r,load_scenes(),n,dm=True,seats=5,spacing=600,reaction=44,inplace=True)
        if env.worlds.size(1)!=states.shape[-1]:
            raise RuntimeError('simulator layout mismatch')
        for w in range(worlds):
            ss = torch.from_numpy(states[:,w].copy()).cuda()
            seat = slice(w*5,(w+1)*5)
            rec = torch.from_numpy(records[:,seat].copy()).transpose(0,1)
            assert steps % T == 0
            for t in range(0,steps,T):
                images, pose = [],[]
                for sub in ss[t:t+T].split(n):
                    env.worlds.copy_(sub)
                    env.project()
                    rows = env.scan()
                    pose.append(env.select(rows)[...,:9])
                    rgb = env.view()
                    hud(rgb,rows[:,:10].repeat_interleave(5,0),env.ids().flatten())
                    images.append(rgb.clone().view(n,5,240,320,3))
                rgb = torch.cat(images).transpose(0,1).contiguous()
                obs = torch.cat(pose).transpose(0,1).cpu()
                if not (obs[...,7]>0).all():
                    raise RuntimeError('native samples contain dead POVs')
                fresh = torch.ones(5,T,dtype=torch.bool,device='cuda')
                fresh[:,1:] = rec[:,t:t+T-1,4].bool().cuda()
                # Dummy tail is masked. Do not forecast through DM respawns.
                p = torch.zeros(5,T+TAIL,9)
                p[:,:T] = obs
                a,y = [torch.from_numpy(v[t:t+T,seat].copy()).transpose(0,1) for v in (actions,labels)]
                yield pack(rgb,a,p,rec[:,t:t+T,5].long(),fresh,y,torch.ones(5,T,dtype=torch.bool),
                           [seed,w,t,perturb],vision,motion)


@torch.no_grad()
def build(rank, smoke):
    root = ROOT/('tiny' if smoke else 'data')
    root.mkdir(exist_ok=True,parents=True)
    vision = encoder(VISION)
    motion,hud = Motion('cuda',grid=True), TeamHUD('cuda')
    records = [r for r in json.loads(Path('/seven/index.json').read_text()) if r['map']=='de_dust2']
    start = time.monotonic()
    for split in ('dev','train'):
        for src in ('native','human'):
            path = root/f'{split}_{src}_{rank}.pt'
            if path.exists():
                continue
            dev = split=='dev'
            groups = 1 if smoke else 2 if dev else 8
            if src=='native':
                stream = native(690000+100*dev+rank,groups,T if smoke else 256 if dev else 512,
                                bool(rank%2),vision,motion,hud)
            else:
                rows = [r for r in records if r['split']==split][rank::4]
                stream = human(rows[:1 if smoke else 4 if dev else 32],1 if smoke else 4,vision,motion,hud)
            items = list(stream)
            if not items:
                raise RuntimeError(f'no usable examples for {path.name}')
            batch = {}
            for key in items[0]:
                values = [item[key] for item in items]
                batch[key] = values if key=='source' else torch.stack(values)
            del values
            del items
            print('SAVE',path,len(batch['ticks']),int((batch['ticks']>0).sum()),
                  'visible',int(batch['labels'][...,2].gt(0).any(-1).sum()),round(time.monotonic()-start,1))
            write(path,batch)
            del batch


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true')
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    with torch.cuda.stream(torch.cuda.Stream()):
        build(rank,parser.parse_args().smoke)
