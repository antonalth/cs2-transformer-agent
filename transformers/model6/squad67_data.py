"""Deterministic exactly-once DDP schedule with out-of-core, synchronized POV batches."""
from collections import OrderedDict,deque
from concurrent.futures import ThreadPoolExecutor
import random

import torch

from .rl_squad67_index import ROOT
from .slow_report import load
from .squad67 import FUTURE

WORLD = 4
LOCAL = 4


def order(rows,seed,limit=None):
    rng = random.Random(seed)
    rows = list(rows)
    rng.shuffle(rows)
    plan = []
    # Bound random access to about 5 GB of rolling features at a time.
    for i in range(0,len(rows),12):
        clips = []
        for row in rows[i:i+12]:
            choose = list(row['clips'])
            rng.shuffle(choose)
            clips.extend((row['sha'],clip) for clip in choose[:limit])
        rng.shuffle(clips)
        clips.sort(key=lambda c:(c[1][1]-c[1][0])//128)
        batches = [clips[j:j+WORLD*LOCAL] for j in range(0,len(clips),WORLD*LOCAL)]
        rng.shuffle(batches)
        plan.extend(batches)
    if limit is None and sum(c[-1] for batch in plan for _,c in batch)!=sum(r['frames'] for r in rows):
        raise RuntimeError('lost training labels')
    return plan


class Reader:
    def __init__(self,root=ROOT):
        self.cache = OrderedDict()
        self.root = root

    def read(self,sha):
        if sha not in self.cache:
            item = load(self.root/(sha+'.pt'))
            if item['sha']!=sha:
                raise ValueError('incorrect feature identity')
            self.cache[sha] = item
            if len(self.cache)>15:
                self.cache.popitem(last=False)
        self.cache.move_to_end(sha)
        return self.cache[sha]

    def batch(self,pairs,pin=True):
        t = 8*((max(c[1]-c[0] for _,c in pairs)+7)//8)
        b = len(pairs)
        feats = torch.zeros(b,5,t,519,dtype=torch.bfloat16,pin_memory=pin)
        pose = torch.zeros(b,5,t+FUTURE,9,pin_memory=pin)
        action = torch.zeros(b,5,t,4,11,pin_memory=pin)
        valid = torch.zeros(b,5,t,dtype=torch.bool,pin_memory=pin)
        live = torch.zeros_like(valid,pin_memory=pin)
        for i,(sha,(a,end,stop,slots,count)) in enumerate(pairs):
            source = self.read(sha)
            length = end-a
            tail = min(stop,end+FUTURE)-a
            idx = torch.tensor(slots,dtype=torch.long)
            def window(key,n=length):
                return source[key][a:a+n].index_select(1,idx).transpose(0,1)
            s = slice(0,len(slots))
            feats[i,s,:length] = window('features')
            pose[i,s,:tail] = window('pose',tail)
            action[i,s,:length] = window('action')
            valid[i,s,:length] = window('valid')
            live[i,s,:length] = pose[i,s,:length,7]>0
            if int(valid[i].sum())!=count or (valid[i] & ~live[i]).any():
                raise RuntimeError(f'coverage failure {sha}')
        return feats,pose,action,valid,live


def batches(plan,rank):
    reader = Reader()
    iterator = iter(plan)
    pending = deque()
    with ThreadPoolExecutor(1) as pool:
        while True:
            while len(pending)<3 and (batch:=next(iterator,None)) is not None:
                part = batch[rank::WORLD]
                n = sum(c[-1] for _,c in part)
                total = sum(c[-1] for _,c in batch)
                # All ranks must participate in the final collective even when empty.
                pending.append((pool.submit(reader.batch,part or batch[:1]),n,total))
            if not pending:
                return
            task,n,total = pending.popleft()
            yield tuple(x.cuda(non_blocking=True) for x in task.result()),n,total
