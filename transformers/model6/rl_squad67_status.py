"""Read-only inventory of cached demos, coverage and current model stage."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil

import numpy as np

from .rl_squad67_index import ROOT
from .rl_squad67_cache import partitions


def measure(row):
    with np.load(Path('/archive/scenes')/row['file'],allow_pickle=False) as scene:
        count = len(scene['tick'])
    # BF16 visual vectors, float32 poses and action labels, one bool per slot.
    size = count*10*(2*519+4*(9+4*11)+1)
    path = ROOT/(row['sha']+'.pt')
    disk = path.stat().st_size if path.is_file() else 0
    return row['sha'],(size,disk)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name',nargs='?',default='squad67night')
    args = parser.parse_args()
    if not args.name.isidentifier():
        parser.error('invalid run')
    rows = json.loads((ROOT/'index.json').read_text())['items']
    with ThreadPoolExecutor(8) as pool:
        sizes = dict(pool.map(measure,rows))
    def describe(label,items):
        data = [sizes[r['sha']] for r in items]
        print(label,dict(demos=len(items),ready=sum(b>0 for _,b in data),
                         labels=sum(r['frames'] for r in items),payload_gb=round(sum(a for a,_ in data)/1e9,3),
                         written_gb=round(sum(b for _,b in data)/1e9,3)))
    describe('all',rows)
    describe('validation',[r for r in rows if r['split']=='dev'])
    for j,wave in enumerate(partitions(rows)):
        describe(f'group {j}',wave)
    print('disk free GB',round(shutil.disk_usage(ROOT).free/1e9))
    metric = Path('/out')/args.name/'events.jsonl'
    if metric.is_file():
        for row in metric.read_text().splitlines()[-3:]:
            print(row)


if __name__=='__main__':
    main()
