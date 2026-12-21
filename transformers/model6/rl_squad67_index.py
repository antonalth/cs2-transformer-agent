"""One record per continuous team clip across all seven maps, no holdout leakage."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path('/out/rolling67')
INDEX = Path('/seven/index.json')
MAX_T = 960


def boundaries(ticks,rounds,ids,players):
    side = players[...,6]
    alive = (players[...,7]>0) & np.isin(side,(2,3))
    # Keep team slots fixed. A newly active player starts a new clip.
    change = ((np.diff(ticks)!=4) | (np.diff(rounds)!=0) | (ids[1:]!=ids[:-1]).any(1)
              | (alive[1:] & (~alive[:-1] | (side[1:]!=side[:-1]))).any(1))
    return alive,np.r_[0,np.flatnonzero(change)+1,len(ticks)]


def clips(ticks,rounds,ids,players,valid):
    live,cuts = boundaries(ticks,rounds,ids,players)
    if (valid & ~live).any():
        raise ValueError('action without an active player')
    for lo,hi in zip(cuts[:-1],cuts[1:]):
        for side in (2,3):
            slots = np.where(live[lo] & (players[lo,:,6]==side))[0]
            if len(slots)>5:
                raise ValueError('too many players on team')
            if not len(slots):
                continue
            for start in range(lo,hi,MAX_T):
                stop = min(start+MAX_T,hi)
                good = valid[start:stop,slots]
                if not good.any():
                    continue
                # Preserve all earlier unlabelled observations. Skip unlabelled tails.
                end = start+1+int(np.where(good.any(1))[0][-1])
                yield [int(start),int(end),int(hi),slots.tolist(),int(good.sum())]


def inspect(row, scenes=Path('/archive/scenes'), native=Path('/seven/native')):
    sha = row['sha']
    with np.load(scenes/row['file'],allow_pickle=False) as z:
        if str(z['source_sha256'])!=sha or str(z['map'])!=row['map']:
            raise ValueError(sha)
        players = z['players'].reshape(-1,10,9)
        valid = z['valid'].all(-1)
        seq = list(clips(z['tick'],z['round'],z['steamid'],players,valid))
    if int(valid.sum())!=row['frames'] or sum(q[-1] for q in seq)!=row['frames']:
        raise ValueError(f'coverage mismatch {sha}')
    if not (native/(sha+'.npz')).is_file():
        raise FileNotFoundError(sha)
    xy = np.clip(np.floor(players[valid,:2]/192).astype(int)+24,0,47)
    radar = np.bincount(xy[:,0]*48+xy[:,1],minlength=2304)
    keys = ('sha','map','series','file','split','frames')
    return dict({k:row[k] for k in keys},clips=seq),radar


def main(root=ROOT, index=INDEX, scenes=Path('/archive/scenes'), native=Path('/seven/native')):
    root.mkdir(exist_ok=True)
    raw = index.read_bytes()
    rows = json.loads(raw)
    train = [r for r in rows if r['split']=='train']
    if {r['series'] for r in train} & {r['series'] for r in rows if r['split']!='train'}:
        raise ValueError('leaked series')
    if len(set(r['sha'] for r in rows))!=len(rows):
        raise ValueError('duplicate demos')
    dev = []
    for name in sorted({r['map'] for r in train}):
        dev.extend([r for r in rows if r['map']==name and r['split']=='dev'][:2])
    roads,items = {},[]
    with ThreadPoolExecutor(10) as pool:
        for record,counts in pool.map(lambda row: inspect(row, scenes, native),dev+train):
            items.append(record)
            if record['split']=='train':
                roads[record['map']] = roads.get(record['map'],0)+counts
            if len(items)%100==0:
                print(len(items),flush=True)
    print(Counter(r['map'] for r in train),sum(r['frames'] for r in train),
          sum(len(r['clips']) for r in items if r['split']=='train'),flush=True)
    payload = dict(digest=hashlib.sha256(raw).hexdigest(),items=items,
                   roads={m:(a>0).tolist() for m,a in roads.items()})
    file = root/'index.json'
    tmp = file.with_suffix('.partial')
    tmp.write_text(json.dumps(payload,separators=(',',':')))
    tmp.replace(file)


if __name__=='__main__':
    main()
