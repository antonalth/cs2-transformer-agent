"""One split per connected series/roster group. Index every contiguous labelled POV."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import time
from pathlib import Path

import numpy as np

from .index import digest
from .seven_prepare import MAPS, inventory


def segments(tick, rounds, ids, valid):
    cuts = (np.diff(tick) != 4) | (np.diff(rounds) != 0) | (ids[1:] != ids[:-1]).any(1)
    result = []
    for slot, ok in enumerate(valid.all(-1).T):
        starts = np.flatnonzero(ok & np.r_[True, cuts | ~ok[:-1]])
        stops = np.flatnonzero(ok & np.r_[cuts | ~ok[1:], True]) + 1
        for a, b in zip(starts.tolist(), stops.tolist(), strict=True):
            result.extend((i, slot, min(b-i, 960)) for i in range(a, b, 960))
    return result


def describe(archive, catalog, row):
    sha = row['sha256']
    info = catalog[sha]
    with np.load(archive/'scenes'/row['file']) as z:
        if str(z['source_sha256']) != sha or str(z['map']) != row['map']:
            raise ValueError(f'wrong scene identity {sha}')
        ids = z['steamid']
        groups = [digest(json.dumps(g.tolist()).encode()) for g in np.unique(ids, axis=0)]
        spans = segments(z['tick'], z['round'], ids, z['valid'])
    if sum(s[2] for s in spans) != row['pov_frames']:
        raise ValueError(f'lost frames {sha}')
    return dict(sha=sha, file=row['file'], map=row['map'], groups=groups, frames=row['pov_frames'],
                series=info['url'].split('/')[-2], official=info['cs10k_split'], part=info['part'],
                spans=spans)


def partition(records, known):
    # Union across series and *all* rosters, including stand-in and multipart demos.
    parent = {}
    def root(key):
        while parent.setdefault(key, key) != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for r in records:
        for group in r['groups']:
            parent[root(group)] = root(r['series'])
    components = defaultdict(list)
    for r in records:
        components[root(r['series'])].append(r)
    for rows in components.values():
        groups = {g for r in rows for g in r['groups']}
        tags = {r['official'] for r in rows} | {known.get(g, '') for g in groups}
        if 'test' in tags or 'quarantine' in tags:
            split = 'test'
        elif 'val' in tags or 'dev' in tags or any(g not in known and int(g, 16) % 10 == 0 for g in groups):
            split = 'dev'
        else:
            split = 'train'
        for r in rows:
            r['split'] = split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--wait', type=int, default=0, help='maximum seconds to wait for atomic native files')
    args = parser.parse_args()
    archive, dest = Path('/archive'), Path('/seven')
    data = json.loads(Path('/work/splits.json').read_text())
    known = {data['groups'][key]: split for key, split in data['split'].items()}
    with (archive/'catalog.csv').open() as f:
        catalog = {r['sha256']: r for r in csv.DictReader(f)}
    order = inventory(archive)
    rows = sorted(order, key=lambda r: r['sha256'])
    if set(catalog) != {r['sha256'] for r in rows}:
        raise ValueError('catalog mismatch')
    with ThreadPoolExecutor(5) as pool:
        records = list(pool.map(lambda row: describe(archive, catalog, row), rows))
    partition(records, known)
    for name in MAPS:
        group = [r for r in records if r['map'] == name]
        stats = {split: [len(selected), round(sum(r['frames'] for r in selected)/57600, 2)]
                 for split in ('train', 'dev', 'test')
                 if (selected := [r for r in group if r['split'] == split])}
        print(name, stats)
        if 'train' not in stats or 'dev' not in stats:
            raise ValueError(f'missing split {name}')
    print('split', Counter(r['split'] for r in records))
    if args.verify:
        deadline = time.monotonic() + args.wait
        lookup = {r['sha']: r for r in records}
        def verify(item):
            row = lookup[item['sha256']]
            path = dest/'native'/(row['sha']+'.npz')
            while not path.exists() and time.monotonic() < deadline:
                time.sleep(2)
            with np.load(path) as z, np.load(archive/'scenes'/row['file']) as scene:
                if str(z['sha']) != row['sha'] or str(z['scene']) != row['file']:
                    raise ValueError('sidecar identity mismatch')
                np.testing.assert_array_equal(z['tick'], scene['tick'])
                np.testing.assert_array_equal(z['ids'], scene['steamid'])
                shape = z['ids'].shape
                if (z['status'].shape != (*shape, 11) or z['mouse'].shape != (*shape, 4, 2)
                        or z['buttons'].shape != (*shape, 4)):
                    raise ValueError(f"sidecar shape mismatch {row['sha']}")
        with ThreadPoolExecutor(4) as pool:
            for i, _ in enumerate(pool.map(verify, order), 1):
                if i % 100 == 0:
                    print('verified', i)
    payload = json.dumps(records, separators=(',', ':')).encode()
    name = 'index.json' if args.verify else 'preview.json'
    tmp = dest/(name+'.tmp')
    tmp.write_bytes(payload)
    tmp.replace(dest/name)
    print(name, digest(payload), len(records))


if __name__ == '__main__':
    main()
