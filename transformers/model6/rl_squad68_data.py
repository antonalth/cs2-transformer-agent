"""One fixed sample of the rolling team cache, reused identically across all arms."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random

import torch

from .executor_data import write
from .rl_squad67_index import ROOT
from .squad67_data import Reader

OUT = Path('/out/squad68/samples')
T = 384


def sample(row):
    rng = random.Random(int(row['sha'][:16],16))
    eligible = [c for c in row['clips'] if c[1]-c[0]>=T]
    rng.shuffle(eligible)
    pairs = [(row['sha'],c) for c in eligible[:16 if row['split']=='train' else 64]]
    if not pairs:
        return None
    data = Reader().batch(pairs,pin=False)
    starts = [rng.randint(0,c[1]-c[0]-T) for _,c in pairs]
    out = [torch.stack([v[:,i:i+T+(240 if j==1 else 0)] for v,i in zip(x,starts)])
           for j,x in enumerate(data)]
    keep = out[3].any((1,2))
    return [x[keep] for x in out]


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    records = json.loads((ROOT/'index.json').read_text())['items']
    for split in ('dev','train'):
        rows = [r for r in records if r['map']=='de_dust2' and r['split']==split]
        n = count = 0
        with ThreadPoolExecutor(5) as pool:
            for j in range(0,len(rows),16):
                batch = [v for v in pool.map(sample,rows[j:j+16]) if v is not None]
                if not batch:
                    continue
                tensors = tuple(map(torch.cat,zip(*batch)))
                path = OUT/f'{split}{j:03}.pt'
                if path.exists():
                    raise FileExistsError(path)
                write(path,tensors)
                n += len(tensors[0])
                count += int(tensors[3].sum())
                print(split,j,n,count,flush=True)
        print(split,len(rows),'demos',n,'clips',count,'labels',count/57600,'hours',flush=True)


if __name__=='__main__':
    main()
