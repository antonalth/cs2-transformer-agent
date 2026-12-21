"""Intervene on selected visual pooling and temporal heads at inference only."""

import json
import numpy as np
import torch

from .attention_probe import CACHE, OUT, MODEL, VISION, FusedMotion, Vision, load, labels, pack, metrics


def measure(net, p, f, mouse, target):
    y = {}

    def evaluate(name, patch=p, motion=f):
        pred = net(patch[None], motion[None])[0]
        row = metrics(pred[None, 476:], mouse[None, 476:], target[None, 476:])
        y[name] = [row['drift'], row['movement'], row['turn_per_second']]

    evaluate('intact')
    # Drop a single visual head's output before the output projection, for all queries.
    W = net.pool.out_proj.weight
    orig = W.clone()
    for i, chunk in enumerate(W.chunk(8, 1)):
        try:
            chunk.zero_()
            evaluate('pool' + str(i + 1))
        finally:
            W.copy_(orig)
    for i in range(8):

        def remove(module, args):
            output = args[0].clone()
            output[..., i * 64 : (i + 1) * 64] = 0
            return (output,)

        hook = net.blocks[3].proj.register_forward_pre_hook(remove)
        try:
            evaluate('layer4head' + str(i + 1))
        finally:
            hook.remove()

    def shorten(m, args):
        x, cos, sin, _, cache, write = args
        return (x, cos, sin, mask, cache, write)

    # Restrict direct attention at every layer. Earlier hidden states may carry older information.
    frames = torch.arange(3840, device='cuda') // 4
    age = frames[:, None] - frames[None, :]
    hooks = [b.register_forward_pre_hook(shorten) for b in net.blocks]
    try:
        for length in (256, 64, 16, 4, 2):
            mask = (age >= 0) & (age < length)
            evaluate('window' + str(length))
    finally:
        for h in hooks:
            h.remove()
    evaluate('recheck')
    assert y['intact'] == y['recheck']
    return y


@torch.no_grad()
def main():
    clips = json.loads((CACHE / 'clips.json').read_text())
    net = load(MODEL).requires_grad_(False)
    vision = Vision(VISION, 631, 0, 0, motion_cls=FusedMotion)
    del vision.shared
    rows = []
    for i, c in enumerate(clips):
        with np.load(CACHE / c['file']) as z:
            rgb, mouse, keys = [torch.tensor(z[k], device='cuda') for k in ('rgb', 'mouse', 'keys')]
        vision.features(rgb)
        # Each projection intervention must see fresh autocast weights.
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            rows.append(measure(net, *vision.local[:2], mouse, pack(labels(mouse, keys))))
        if i % 12 == 0:
            print(i, flush=True)
    (OUT / 'heads.json').write_text(json.dumps(rows, allow_nan=False))
    for k in rows[0]:
        print(k, np.mean([r[k] for r in rows], 0))


if __name__ == '__main__':
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
