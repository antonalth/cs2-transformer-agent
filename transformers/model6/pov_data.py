"""Offline demo metadata for paired views. No RGB or future actions are read here."""

import hashlib
from pathlib import Path
import argparse
import json
import numpy as np
from demoparser2 import DemoParser


def family(name, mesh=False):
    name = str(name).lower()
    if mesh:
        family_id = {'awp': 4, 'ak-47': 5, 'm4a4': 6, 'm4a1-s': 7, 'ssg 08': 8}.get(name)
        if family_id is not None:
            return family_id
    if any(s in name for s in ('knife', 'bayonet', 'karambit', 'daggers', 'kukri', 'talon')):
        return 3
    if any(s in name for s in ('grenade', 'molotov', 'flashbang', 'c4', 'incendiary')):
        return 2
    if any(
        s in name
        for s in (
            'glock',
            'usp',
            'p250',
            'tec-9',
            'five-seven',
            'p2000',
            'cz75',
            'desert eagle',
            'dual berettas',
            'revolver',
        )
    ):
        return 1
    return 0


# Index corresponds to the pinned renderer's CS2_WPN_* enum. Unknown
# items stay absent instead of acquiring an unrelated team default.
ITEMS = {
    name: i
    for i, name in enumerate(
        (
            'knife',
            'glock-18',
            'usp-s',
            'desert eagle',
            'ak-47',
            'm4a4',
            'awp',
            'c4',
            'm4a1-s',
            'galil ar',
            'famas',
            'mp9',
            'mac-10',
            'five-seven',
            'p250',
            'tec-9',
            'ssg 08',
            'high explosive grenade',
            'p2000',
            'dual berettas',
            'cz75-auto',
            'r8 revolver',
            'mp7',
            'mp5-sd',
            'ump-45',
            'p90',
            'pp-bizon',
            'nova',
            'xm1014',
            'mag-7',
            'sawed-off',
            'm249',
            'negev',
            'sg 553',
            'aug',
            'g3sg1',
            'scar-20',
            'zeus x27',
            'flashbang',
            'smoke grenade',
            'molotov',
            'incendiary grenade',
            'decoy grenade',
        )
    )
}
ITEMS.update({'he grenade': 17, 'hegrenade': 17, 'c4 explosive': 7})


def item_id(name):
    key = str(name).lower()
    return 0 if family(key) == 3 else ITEMS.get(key, -1)


def animation_status(tick, player, item, scoped, reloading, shot_time):
    """Causal 16 Hz samples, time on the penultimate axis. Never infer events across gaps."""

    def previous(a):
        return np.roll(a, 1, axis=-2)

    same = (tick - previous(tick) == 4) & (player == previous(player)) & (item >= 0)
    same[..., 0, :] = False
    switch = same & (previous(item) >= 0) & (item != previous(item))
    continuing = same & (item == previous(item))
    shot = continuing & (shot_time > previous(shot_time)) & (shot_time > 0)

    def elapsed(start, reset):
        # Seconds since the observed transition, quantized to milliseconds.
        index = np.arange(tick.shape[-2])[:, None]
        edge = np.maximum.accumulate(np.where(start | reset, index, -1), axis=-2)
        active = (edge >= 0) & np.take_along_axis(start, np.maximum(edge, 0), axis=-2)
        return np.where(active, np.rint((index - edge) * 62.5), -1).astype(np.int32)

    draw = elapsed(switch, ~continuing | reloading | shot)
    reload = elapsed(reloading & (~continuing | ~previous(reloading)), ~reloading)
    fire = elapsed(shot, ~continuing | reloading)
    return np.stack((scoped, draw, reload, fire), axis=-1).astype(np.int32)


def metadata(path, tick, player, mesh=False, character=False, viewmodel=False):
    import pandas as pd

    demo = DemoParser(str(path))
    fields = ['balance', 'armor_value', 'active_weapon_name', 'active_weapon_ammo']
    if viewmodel:
        fields.extend(['is_scoped', 'is_in_reload', 'last_shot_time'])
    df = demo.parse_ticks(
        fields,
        ticks=np.unique(tick).astype(int).tolist(),
    )
    starts = np.sort(demo.parse_event('round_freeze_end').tick.unique())
    index = np.searchsorted(starts, tick, side='right') - 1
    seconds = 115 - (tick - starts[index]) // 64
    df = df.set_index(['tick', 'steamid'])
    requested = pd.MultiIndex.from_arrays([tick.ravel(), player.ravel()])
    df = df.loc[~df.index.duplicated()].reindex(requested)
    if df.balance.isna().all():
        raise ValueError(f'no matching players in {path}')
    kinds = {s: family(s, mesh) for s in df.active_weapon_name.unique()}
    result = np.full((*tick.shape, 7 if character else 6), -1, np.int32)
    result[..., 0:3] = (
        df[['armor_value', 'balance', 'active_weapon_ammo']].fillna(-1).to_numpy().reshape(*tick.shape, 3)
    )
    result[..., 4] = np.where((index >= 0) & (seconds > 0), seconds, -1)
    result[..., 5] = df.active_weapon_name.map(kinds).fillna(0).to_numpy().reshape(tick.shape)
    result[..., 2][np.isin(result[..., 5], [2, 3])] = -1
    if character:
        items = {s: item_id(s) for s in kinds}
        result[..., 6] = df.active_weapon_name.map(items).fillna(-1).to_numpy().reshape(tick.shape)
        print('unmapped', [str(k) for k, v in items.items() if v < 0])
    if viewmodel:

        def array(key, value):
            return df[key].to_numpy(dtype=type(value), na_value=value).reshape(tick.shape)

        extra = animation_status(
            tick,
            player,
            result[..., 6],
            array('is_scoped', False).astype(bool),
            array('is_in_reload', False).astype(bool),
            array('last_shot_time', 0.0),
        )
        result = np.concatenate((result, extra), axis=-1)
    return result


def parse(root, data, split, profile):
    folder = root / 'paired_dust' / split
    clips = json.loads((folder / 'clips.json').read_text())
    states = np.load(folder / 'states.npy', mmap_mode='r')
    result = np.empty((*states.shape[:2], 6), np.int32)
    extra = {}
    vm = profile == 'viewmodel'
    if profile in ('character', 'viewmodel'):
        extra['items'] = np.empty((*states.shape[:2], 14 if vm else 10), np.int32)
    demos = [Path(c[1][0]).parent.name for c in clips]
    for name in sorted(set(demos)):
        rows = [i for i, d in enumerate(demos) if d == name]
        ticks = states[rows, :, 106].astype(np.int64)
        players = np.broadcast_to(np.array([clips[i][0][2] for i in rows])[:, None], ticks.shape)
        path = data / 'demos' / f'{name}.dem'
        if profile in ('character', 'viewmodel'):
            (sha,) = {clips[i][0][0] for i in rows}
            (scene,) = (root / 'dev_scenes').glob(f'{sha}-*.npz')
            with np.load(scene) as demo:
                if str(demo['source_sha256']) != sha:
                    raise ValueError(f'wrong scene for {name}')
                pos = np.searchsorted(demo['tick'], ticks)
                np.testing.assert_array_equal(demo['tick'][pos], ticks)
                actors = demo['steamid'][pos]
            slot = states[rows, :, 107].astype(int)
            np.testing.assert_array_equal(np.take_along_axis(actors, slot[..., None], -1)[..., 0], players)
            meta = metadata(path, np.broadcast_to(ticks[..., None], actors.shape), actors, True, True, vm)
            selected = np.take_along_axis(meta, slot[..., None, None], -2)[..., 0, :]
            result[rows] = selected[..., :6]
            extra['items'][rows, :, :10] = meta[..., 6]
            if vm:
                extra['items'][rows, :, 10:] = selected[..., 7:]
                print(
                    'clips with draw / reload / shot',
                    [np.array(rows)[(selected[..., k] == 0).any(1)].tolist() for k in (8, 9, 10)],
                )
        else:
            result[rows] = metadata(path, ticks, players, profile == 'mesh')
        print(name, len(rows), np.bincount(result[rows, :, 5].ravel()))
    np.savez(
        root / profile / f'{split}.npz',
        status=result,
        **extra,
        digest=hashlib.sha256((folder / 'clips.json').read_bytes()).hexdigest(),
    )


def snapshot(root, profile):

    from .subset import load_split

    dest = root / profile / 'status'
    dest.mkdir(exist_ok=True)
    for demo in load_split(root / 'dust31', 'train'):
        name = dest / f'{demo.sha}.npz'
        if name.exists():
            continue
        path = Path('/archive/demos') / f'{demo.sha}.dem'
        with path.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != demo.sha:
                raise ValueError('demo mismatch')
        ticks = np.broadcast_to(demo.tick[:, None], demo.ids.shape).astype(np.int64)
        status = metadata(
            path,
            ticks,
            demo.ids,
            profile != 'pov',
            profile in ('character', 'viewmodel'),
            profile == 'viewmodel',
        )
        print(demo.sha, len(ticks), np.bincount(status[..., 5].ravel()))
        tmp = name.with_suffix('.tmp.npz')
        np.savez_compressed(tmp, status=status, tick=demo.tick, ids=demo.ids)
        tmp.replace(name)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('data', type=Path)
    p.add_argument('--split', choices=['train', 'dev', 'snapshot'], default='dev')
    p.add_argument('--mesh', action='store_true')
    p.add_argument('--character', action='store_true')
    p.add_argument('--viewmodel', action='store_true')
    args = p.parse_args()
    args.character |= args.viewmodel
    if args.character and args.split == 'train':
        p.error('character metadata uses dev for comparisons and snapshot for BC')
    profile = 'character' if args.character else ('mesh' if args.mesh else 'pov')
    if args.viewmodel:
        profile = 'viewmodel'
    (args.root / profile).mkdir(exist_ok=True)
    if args.split == 'snapshot':
        snapshot(args.root, profile)
    else:
        parse(args.root, args.data, args.split, profile)
