"""Re-extract the original seven-map splits with calibrated current-frame scope labels."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import tempfile
import time

import numpy as np

from .replay import SCOPED_SCHEMA, extract
from .seven_index import segments

# Renderer weapon ID -> horizontal FOV by level. Reject unknown camera states.
ZOOM_FOV = {6: (40, 10), 16: (40, 15), 33: (45,), 34: (45,), 35: (40, 15), 36: (40, 15)}


def calibrate(item, level, fov):
    """Use only the starting observation. Missing or contradictory zoom data stays masked."""
    known = level == 0
    for weapon, angles in ZOOM_FOV.items():
        for zoom, degrees in enumerate(angles, 1):
            known |= (item == weapon) & (level == zoom) & (fov == degrees)
    return known


def save(path, **arrays):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        np.savez(tmp, **arrays)
    Path(tmp.name).replace(path)


def build(row):
    from demoparser2 import DemoParser
    from .pov_data import metadata

    sha = row['sha']
    raw = Path('/archive/demos') / (sha + '.dem')
    dest = Path('/scoped')
    scene = dest/'scenes'/f"{sha}-v{SCOPED_SCHEMA}-{version('demoparser2')}.npz"
    native = dest/'native'/(sha+'.npz')
    if not (scene.exists() and native.exists()):
        with raw.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != sha:
                raise ValueError(f'wrong raw demo {sha}')
        parser = DemoParser(str(raw))
        header = parser.parse_header()
        if header['map_name'] != row['map']:
            raise ValueError(f'wrong map {sha}')
        a = extract(parser, native=True, calibrated=True)
        tick, ids = a['tick'], a['steamid']
        with np.load(Path('/seven/native')/native.name) as old:
            # A timestamp where all active seats scoped may have vanished in v4.
            # Reuse HUD metadata only for identical timelines.
            if str(old['sha']) != sha or str(old['scene']) != row['file']:
                raise ValueError(f'wrong v4 source {sha}')
            ix = np.searchsorted(tick, old['tick'])
            np.testing.assert_array_equal(tick[ix], old['tick'])
            np.testing.assert_array_equal(ids[ix], old['ids'])
            np.testing.assert_array_equal(a['delta64'][ix], old['mouse'])
            np.testing.assert_array_equal(a['buttons64'][ix], old['buttons'])
            status = old['status'] if len(ix) == len(tick) else metadata(
                raw, np.broadcast_to(tick[:, None], ids.shape), ids, mesh=True, character=True, viewmodel=True)
        levels, fovs = a.pop('zoom'), a.pop('fov')
        level, fov = levels[..., 0], fovs[..., 0]
        live = a['players'][..., 7] > 0
        if ((status[..., 7].astype(bool) != (level != 0)) & live).any():
            raise ValueError(f'scope alignment {sha}')
        known = calibrate(status[..., 6], level, fov)
        a['valid'] &= known[..., None]
        status[..., 7] = np.where(known, level, 0)
        valid = a['valid'].all(-1)
        if not np.isfinite(a['delta64'][valid]).all():
            raise ValueError(f'nonfinite controls {sha}')
        with np.load(Path('/archive/scenes')/row['file']) as old:
            np.testing.assert_array_equal(a['valid'][ix] & (level[ix, :, None] == 0), old['valid'])
        save(native, sha=sha, scene=scene.name, tick=tick, ids=ids, status=status,
             mouse=a.pop('delta64'), buttons=a.pop('buttons64'), zoom=levels, fov=fovs)
        save(scene, **a, schema=SCOPED_SCHEMA, source_sha256=sha, map=row['map'], patch=header['patch_version'])
    with np.load(scene) as z, np.load(native) as n:
        if (str(n['scene']) != scene.name or str(n['sha']) != sha or str(z['source_sha256']) != sha
                or str(z['map']) != row['map'] or int(z['schema']) != SCOPED_SCHEMA):
            raise ValueError(f'incompatible scope cache {sha}')
        np.testing.assert_array_equal(z['tick'], n['tick'])
        np.testing.assert_array_equal(z['steamid'], n['ids'])
        valid = z['valid']
        spans = segments(z['tick'], z['round'], z['steamid'], valid)
        ok = valid.all(-1)
        status = n['status']
        zoom, fov = n['zoom'][..., 0], n['fov'][..., 0]
        mask = (zoom != 0) & (z['players'][..., 7] > 0)
        if (int((ok & ~mask).sum()) != row['frames'] or sum(q[-1] for q in spans) != ok.sum()
                or (ok & (zoom != status[..., 7])).any()):
            raise ValueError(f'coverage mismatch {sha}')
        counts = Counter(live_scoped=int(mask.sum()), valid_scoped=int((mask & ok).sum()),
                         second=int(((zoom == 2) & ok).sum()), invalid_camera=int(
                             (mask & ~calibrate(status[..., 6], zoom, fov)).sum()))
        combos = np.stack([status[..., 6][mask], zoom[mask], fov[mask]], axis=1)
        for key, count in zip(*np.unique(combos, axis=0, return_counts=True)):
            counts['item_level_fov_' + '_'.join(map(str, key))] = int(count)
    return dict(row, file=scene.name, frames=int(ok.sum()), spans=spans), counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=24)
    parser.add_argument('--limit', type=int, help='small smoke run, never publishes an index')
    args = parser.parse_args()
    root = Path('/scoped')
    for name in ('scenes', 'native'):
        (root/name).mkdir(exist_ok=True, parents=True)
    rows = json.loads(Path('/seven/index.json').read_bytes())
    totals = {split: Counter() for split in ('train', 'dev', 'test')}
    records = []
    start = time.monotonic()
    with ProcessPoolExecutor(args.workers) as pool:
        for record, counts in pool.map(build, rows[:args.limit]):
            records.append(record)
            totals[record['split']].update(counts, demos=1, frames=record['frames'])
            if len(records) % 25 == 0:
                print(len(records), 'of', len(rows), 'elapsed', round(time.monotonic()-start,1), flush=True)
    print(json.dumps(totals, indent=2))
    if args.limit is None:
        from .rl_squad67_index import main as team_index
        for name, data in [('coverage', totals), ('index', records)]:
            tmp = root/(name+'.partial')
            tmp.write_text(json.dumps(data, separators=(',', ':')))
            tmp.replace(root/(name+'.json'))
        team_index(root/'rolling67', root/'index.json', root/'scenes', root/'native')


if __name__ == '__main__':
    main()
