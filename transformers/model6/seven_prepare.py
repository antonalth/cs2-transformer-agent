"""Build atomic, resumable OpenCS2 sidecars for all maps, including held-out demos."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import tempfile
import time

import numpy as np

from .replay import SCHEMA, extract

MAPS = ('de_ancient', 'de_anubis', 'de_dust2', 'de_inferno', 'de_mirage', 'de_nuke', 'de_overpass')


def inventory(archive):
    records = [json.loads(line) for line in (archive/'conversions.jsonl').read_text().splitlines()]
    names = {p.stem for p in (archive/'demos').glob('*.dem')}
    if (len(names) != len(records) or names != {r['sha256'] for r in records}
            or set(MAPS) != {r['map'] for r in records}):
        raise ValueError('incomplete or duplicated conversion inventory')
    return records


def build(archive, dest, record):
    from demoparser2 import DemoParser
    from .pov_data import metadata

    sha = record['sha256']
    raw = archive/'demos'/f'{sha}.dem'
    target = dest/f'{sha}.npz'
    scene = archive/'scenes'/record['file']
    if target.exists():
        with np.load(target) as old:
            if str(old['sha']) != sha or str(old['scene']) != record['file']:
                raise ValueError(f'stale sidecar {target}')
        return
    with raw.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != sha:
            raise ValueError(f'wrong raw demo {sha}')
    arrays = extract(DemoParser(str(raw)), native=True)
    with np.load(scene) as z:
        if str(z['source_sha256']) != sha or str(z['map']) != record['map'] or int(z['schema']) != SCHEMA:
            raise ValueError(f'scene identity mismatch {sha}')
        for k in ('tick', 'round', 'steamid', 'valid', 'mouse', 'buttons'):
            np.testing.assert_array_equal(arrays[k], z[k], err_msg=sha)
    ids, tick = arrays['steamid'], arrays['tick']
    status = metadata(raw, np.broadcast_to(tick[:, None], ids.shape).astype(np.int64), ids,
                      mesh=True, character=True, viewmodel=True)
    if status.shape != (*ids.shape, 11) or not np.isfinite(arrays['delta64'][arrays['valid'].all(-1)]).all():
        raise ValueError(f'invalid native controls or status {sha}')
    with tempfile.NamedTemporaryFile(dir=dest) as tmp:
        np.savez(tmp, sha=sha, scene=record['file'], tick=tick, ids=ids, status=status,
                 mouse=arrays['delta64'], buttons=arrays['buttons64'])
        tmp.flush()
        target.hardlink_to(tmp.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=20)
    parser.add_argument('--archive', type=Path, default=Path('/archive'))
    parser.add_argument('--root', type=Path, default=Path('/seven'))
    args = parser.parse_args()
    records = inventory(args.archive)
    dest = args.root/'native'
    dest.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    failures = []
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = {pool.submit(build, args.archive, dest, r): r for r in records}
        for i, job in enumerate(as_completed(jobs), 1):
            try:
                job.result()
            except Exception as e:
                failures.append(jobs[job]['sha256'])
                print('FAILED', failures[-1], repr(e))
            if i % 10 == 0 or i == len(records):
                print(f'processed {i}/{len(records)}, failures {len(failures)}, elapsed {time.monotonic()-start:.1f}s')
    if failures:
        raise RuntimeError(failures)


if __name__ == '__main__':
    main()
