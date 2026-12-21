"""Small fixed rehearsal banks shared across the four branches. Frozen inputs only."""
import json
from pathlib import Path
import random

import torch

from . import pro_ppo as p
from .pro_duel_report import CLIP,OUT
from .sound_events import replay_events, mode

BANK = OUT/'examples'
SEED = 724813


def cpu(data):
    if isinstance(data,tuple):
        return tuple(cpu(x) for x in data)
    return data.detach().cpu().contiguous().clone()


def write(name,i,inputs,action,mask):
    rgb,patch,motion,fresh,_,pcm,live,_ = inputs
    assert len(rgb)==len(mask)==len(action)==CLIP and fresh[0] and mask.any()
    p.store(BANK/f'{name}-{i}.pt',cpu((rgb,patch,motion,fresh,pcm,action,mask)))


@torch.no_grad()
def prepare(rank):
    BANK.mkdir(exist_ok=True,parents=True)
    spec = json.loads((OUT/'catalog.json').read_text())
    rows,roads,index = p.feed.manifest()
    assert len(spec['train'])==16
    front = p.feed.Frozen(batch=16)
    rehearsal = p.Rehearsal(front,rows,roads)
    on = rehearsal.online
    try:
        for i in range(rank,16,4):
            path = BANK/f'base-{i}.pt'
            if not path.exists():
                p.store(path,cpu(rehearsal.sample(SEED+i)))
            desc = spec['train'][i]
            row = rows[desc['sha']]
            assert row['split']=='train' and row['map']=='de_dust2' and len(desc['clips'])>=32
            source = p.feed.load_replay(row,0)
            table = replay_events(row['sha'],mode()!='legacy')
            scene = p.Scene('de_dust2',seats=1,seed=SEED+i)
            for k,(lo,slot,seen,_) in enumerate(desc['clips'][:32]):
                j = 16*k+i
                if (BANK/f'human-{j}.pt').exists():
                    continue
                clip = (lo,lo+CLIP,lo+CLIP,[slot],CLIP)
                data = p.feed.read_clip(source,clip)
                pcm = torch.from_numpy(scene.replay(source[0],clip,source[3],table))
                inputs,valid,action,_ = on.human((*data,pcm),render_batch=16)
                assert valid[0].all() and len(inputs[0])==CLIP
                contact = torch.zeros(CLIP,dtype=torch.bool)
                contact[seen] = True
                write('human',j,inputs,action[0],contact)
            print('rendered demo',i,flush=True)
    finally:
        on.close()
    # Existing perturbed FFA demonstrations, no exposure to benchmark seeds.
    # Choose only complete decisions where the controller selected a visible target.
    # Keep the entire clip for history. This legacy RGB cache has no audio.
    ids = list(range(1,7))
    output = list(range(rank,512,4))
    rng = random.Random(SEED+rank)
    for shard in ids:
        pool = torch.load(f'/cache/visual_ffa01/{shard}.pt',weights_only=True,map_location='cpu',mmap=True)
        allowed = pool['labels'][...,3].bool().any(-1)&(pool['records'][...,5]==4)
        picks = [(t,b) for t in range(0,len(allowed),CLIP)
                 for b in range(rank,allowed.shape[1],4) if allowed[t+8:t+CLIP,b].sum()>=3]
        rng.shuffle(picks)
        take = (len(output)+6-shard)//(7-shard)
        for t,b in picks[:take]:
            j = output.pop()
            if (BANK/f'bot-{j}.pt').exists():
                continue
            idx = (slice(t,t+CLIP),b)
            rgb = pool['rgb'][idx].contiguous().cuda()
            fresh = pool['reset'][idx].contiguous().cuda()
            fresh[0] = True
            patch,motion = front.features(rgb,fresh)
            inputs = rgb,patch,motion,fresh,None,torch.zeros(CLIP,2,1500),None,None
            write('bot',j,inputs,pool['actions'][idx],allowed[idx])
        del pool
    if output:
        raise ValueError('not enough distinct bot segments')
    print('prepared rank',rank,'GB reserved',torch.cuda.max_memory_reserved()/1e9,flush=True)


def read(name,i):
    return torch.load(BANK/f'{name}-{i}.pt',weights_only=True,map_location='cpu',mmap=True)


def anchor(i):
    def gpu(item):
        return tuple(gpu(x) for x in item) if isinstance(item,tuple) else item.cuda()
    return gpu(read('base',i%16))


def batch(name,ids):
    # Concatenated solo clips, with a planner and trunk reset at every join.
    rows = [read(name,i) for i in ids]
    rgb,patch,motion,fresh,pcm,action,selected = [torch.cat(parts).cuda() for parts in zip(*rows,strict=True)]
    n = len(rgb)
    live = torch.zeros(5,n,dtype=torch.bool,device='cuda')
    live[0] = True
    reset = ~live
    reset[0] = fresh
    inputs = rgb,patch,motion,fresh,torch.arange(n,device='cuda'),pcm,live,reset
    return inputs,action,selected
