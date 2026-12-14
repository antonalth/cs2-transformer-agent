"""Measure replay rendering on changing, shuffled demo frames. No simulator stepping."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .benchmark import report, timed
from .render import BACKENDS, Renderer, Replay


@torch.no_grad()
def benchmark(args):
    replay = Replay(args.scene)
    rows, slots = np.nonzero(replay.valid.all(-1))
    idx = np.random.default_rng(42).permutation(len(rows))
    states = replay.pack(rows[idx], slots[idx]).cuda()
    if len(states) < max(128, max(args.batches)):
        raise ValueError("insufficient valid scenes")
    with Renderer(args.library, args.asset, replay.map, max(128, max(args.batches)),
                  backend=args.backend) as render:
        x = states[:128]
        test = render(x)
        assert torch.equal(test, render(x)) and test.max() > test.min()
        masked = x.clone()
        hp = masked[:, 7:90:9]
        hp.masked_fill_(torch.arange(10, device="cuda") != x[:, -1:], 0)
        changed = (test != render(masked)).flatten(1).any(1).sum().item()
        assert changed, "removing the other players had no effect"
        render.backend = 0
        diff = test.float() - render(x).float()
        render.backend = BACKENDS.index(args.backend)
        mse = diff.square().mean().item()
        report(stage="quality", backend=args.backend, standalone=render.standalone, n=len(x),
               player_frames=changed, mean=test.float().mean().item(), std=test.float().std().item(),
               mae=diff.abs().mean().item(), psnr_db=10*np.log10(255**2/mse) if mse else None,
               exact=mse == 0)
        for width in args.widths:
            render.width, render.height = width, width*3//4
            for batch in args.batches:
                cursor = 0

                def call():
                    nonlocal cursor
                    if cursor + batch > len(states):
                        cursor = 0
                    cursor += batch
                    return render(states[cursor-batch:cursor])

                timed("render", call, batch, args.repeats, backend=args.backend, width=width)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("asset", type=Path)
    p.add_argument("--backend", choices=BACKENDS, default="native")
    p.add_argument("--widths", type=int, nargs="+", default=[160, 320, 640])
    p.add_argument("--batches", type=int, nargs="+", default=[1, 16, 64, 128])
    p.add_argument("--repeats", type=int, default=30)
    args = p.parse_args()
    if (args.repeats <= 0 or any(not 0 < w <= 1920 or w % 4 for w in args.widths)
            or any(not 0 < n <= 4096 for n in args.batches)):
        p.error("invalid resolution, batch size or repeat count")
    benchmark(args)
