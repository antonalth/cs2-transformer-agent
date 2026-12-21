"""Compare map density and opponent difficulty without rendering or using a GPU."""
import argparse
import ctypes as ct
import json
import time

import numpy as np
import torch

from .plan import pack
from .policy import labels
from .data import BITS
from .team_env import DM_BUILD, OUT, PRIORS, spawn_points, contacts
from .rl_density import lives, spawn_stats
from .dm_curriculum import LEVELS, Schedule, DEFAULT_SEATS


def bank(radius):
    points = spawn_points(radius, device='cpu').numpy()
    with np.load(OUT/'rounds.npz', allow_pickle=False) as data:
        gear = np.ascontiguousarray(data['gear'], dtype=np.int32)
    with np.load(PRIORS, allow_pickle=False) as data:
        mouse = torch.tensor(data['mouse'], dtype=torch.float32)
        keys = torch.from_numpy(((data['buttons'][..., None] >> np.asarray(BITS, np.uint64)) & 1).astype(bool))
    clips = torch.cat((mouse, pack(labels(mouse, keys))[..., 2:]), -1).contiguous().numpy()
    if (gear.shape != (2, gear.shape[1], 3) or points.shape[1] != 4 or clips.shape[2:] != (4, 11)
            or not np.isfinite(clips).all() or not np.isfinite(points).all()):
        raise ValueError('invalid CPU simulation bank')
    return points, gear, clips


def run(args):
    dest = OUT/'persistent'/args.name
    dest.mkdir(exist_ok=False, parents=True)
    (dest/'run.json').write_text(json.dumps(vars(args), indent=2))
    points, gear, clips = bank(args.radius)
    lib = ct.CDLL(str(DM_BUILD/'libprobe.so'))
    p, i = ct.c_void_p, ct.c_int
    lib.dm_probe.argtypes = [i, i, i, i, i, ct.c_uint32, p, i, p, i, p, i, i, p]
    with (dest/'results.jsonl').open('x') as out:
        for control in args.control:
            for seats, spacing, reaction in args.cases:
                rec = np.empty((args.duration*16, args.worlds*seats, 6), np.float32)
                start = time.monotonic()
                rc = lib.dm_probe(args.worlds, len(rec), seats, spacing, reaction, args.seed,
                                  points.ctypes.data, len(points), gear.ctypes.data, gear.shape[1],
                                  clips.ctypes.data if control == 'demo' else None,
                                  len(clips), clips.shape[1], rec.ctypes.data)
                elapsed = time.monotonic()-start
                if rc or not np.isfinite(rec).all():
                    raise RuntimeError(f'failed simulator checks: {rc}')
                row = dict(control=control, seats=seats, spacing=spacing, reaction=reaction,
                           seconds=round(elapsed, 2), **contacts(rec), **lives(rec), **spawn_stats(rec))
                print(json.dumps(row), file=out, flush=True)
                print(control, seats, spacing, reaction, {k: row[k] for k in (
                    'first_contact_s', 'first_damage_s', 'first_sight_s', 'visible_at_start_pct',
                    'dead_by_1s_pct', 'contact_by_3s_pct', 'no_contact_10s_pct',
                    'seconds_per_sighting', 'kills', 'deaths', 'seconds')})
                if args.save:
                    np.savez_compressed(dest/f'{control}-{seats}-{spacing}-{reaction}.npz', records=rec)


def scenario(s):
    seats, spacing, ticks = map(int, s.split('/'))
    if not (5 <= seats <= 15 and 0 <= spacing <= 4096 and 12 <= ticks <= 127):
        raise argparse.ArgumentTypeError('expected seats/spacing/reaction ticks')
    return seats, spacing, ticks


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--cases', type=scenario, nargs='+', help='seats/spacing/reaction, e.g. 15/0/12')
    parser.add_argument('--curriculum', action='store_true', help='append the three training stages')
    parser.add_argument('--worlds', type=int, default=12)
    parser.add_argument('--seed', type=int, default=631011)
    parser.add_argument('--radius', type=int, default=0)
    parser.add_argument('--duration', type=int, default=60, choices=range(1, 61))
    parser.add_argument('--control', nargs='+', choices=('demo', 'native'), default=['demo'])
    parser.add_argument('--save', action='store_true')
    args = parser.parse_args()
    if not args.name.isidentifier() or not 1 <= args.worlds <= 256:
        parser.error('expected a fresh identifier and 1 to 256 worlds')
    if args.curriculum:
        schedule = Schedule(DEFAULT_SEATS, len(LEVELS))
        args.cases = (args.cases or []) + [(schedule.seats, *schedule.settings(i)) for i in range(len(LEVELS))]
    if not args.cases:
        parser.error('supply --cases or --curriculum')
    run(args)
