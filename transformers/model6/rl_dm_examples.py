"""Demonstrations from the native controller for simulator-only visual imitation."""
import argparse
import ctypes as ct

import numpy as np

from .dm_curriculum import DEFAULT_SEATS, LEVELS
from .rl_dm_probe import bank
from .team_env import DM_BUILD, contacts


def samples(worlds, frames, seed, perturb=False, ffa=False, *, seats=DEFAULT_SEATS, sound=False):
    if not 5 <= seats <= 15:
        raise ValueError('unsupported simulator roster')
    points, gear, _ = bank(0)
    if ffa and sound:
        raise ValueError('per-tick sound requires team examples')
    name = 'libsound_examples.so' if sound else 'libffa_examples.so' if ffa else 'libexamples.so'
    lib = ct.CDLL(str(DM_BUILD/name))
    i, p = ct.c_int, ct.c_void_p
    lib.dm_examples_v2.argtypes = [i, i, i, i, i, ct.c_uint32, p, i, p, i, p, p, p, i]
    states = np.empty((frames, worlds, lib.dm_bytes()), dtype=np.uint8)
    actions = np.zeros((frames, worlds*seats, 4, 11), dtype=np.float32)
    records = np.empty((frames, worlds*seats, 6), dtype=np.float32)
    fn,extra=lib.dm_examples_v2,()
    if sound:
        ticks=np.zeros((frames,worlds,4,582),np.float32)
        fn=lib.dm_sound
        fn.argtypes=[*lib.dm_examples_v2.argtypes,p]
        extra=(ticks.ctypes.data,)
    result = fn(worlds, frames, seats, *LEVELS[1], seed,
                             points.ctypes.data, len(points), gear.ctypes.data, gear.shape[1],
                             records.ctypes.data, states.ctypes.data, actions.ctypes.data, perturb,*extra)
    if result != 0 or not np.isfinite(actions).all() or not np.isfinite(records).all():
        raise RuntimeError(f'invalid native examples, status {result}')
    return (states, actions, records, ticks) if sound else (states, actions, records)


def annotations(states, records, ffa=False, *, seats=DEFAULT_SEATS):
    lib = ct.CDLL(str(DM_BUILD/('libffa_examples.so' if ffa else 'libexamples.so')))
    assert states.flags.c_contiguous and states.dtype == np.uint8 and states.shape[-1] == lib.dm_bytes()
    lib.dm_annotations.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p]
    if not 5 <= seats <= 15 or records.shape[:2] != (states.shape[0], states.shape[1]*seats):
        raise ValueError('inconsistent roster')
    labels = np.zeros((*records.shape[:2], seats*(2 if ffa else 1), 4), dtype=np.float32)
    count = states.shape[0]*states.shape[1]
    if lib.dm_annotations(states.ctypes.data, count, seats, labels.ctypes.data):
        raise ValueError('bad demo states')
    np.testing.assert_array_equal((labels[..., 2] > 0).any(-1), records[..., 0])
    return labels


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=714001)
    parser.add_argument('--ffa', action='store_true')
    args = parser.parse_args()
    states, actions, records = samples(4, 960, args.seed, ffa=args.ffa)
    labels = annotations(states, records, args.ffa)
    visible = records[..., 0] > 0
    print('Visible', visible.mean(), 'chosen visible', labels[..., 3].sum()/visible.sum())
    print('Reference', states.shape, contacts(records))
    print('Action ranges', actions.min(axis=(0, 1, 2)), actions.max(axis=(0, 1, 2)))
    np.testing.assert_array_equal(records, samples(4, 960, args.seed, ffa=args.ffa)[2])
    print('Repeat with the same seed matched exactly.')
