"""Verify matching simulator starts and estimate paired differences in win rates."""
import argparse
from pathlib import Path

import numpy as np

from .benchmark import report


def compare(root, seed, mode, reference, candidates):
    def read(model):
        data = np.load(root/f'{model}-{seed}-{mode}.npy', allow_pickle=False)
        if not (data[:, 5] == 1).all():
            raise ValueError('incomplete episodes')
        return data

    base = read(reference)
    for name in candidates:
        other = read(name)
        np.testing.assert_array_equal(other[:, 12:14], base[:, 12:14])
        diff = other[:, 6] - base[:, 6]
        delta = diff.mean()
        radius = 1.96*diff.std(ddof=1)/np.sqrt(len(diff))
        report(stage='paired', reference=reference, model=name, seed=seed, mode=mode,
               episodes=len(diff), gained=int((diff > 0).sum()), lost=int((diff < 0).sum()),
               delta=delta, ci95=[delta-radius, delta+radius])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('seed', type=int)
    p.add_argument('reference')
    p.add_argument('candidates', nargs='+')
    args = p.parse_args()
    for mode in (0, 1):
        compare(args.root, args.seed, mode, args.reference, args.candidates)
