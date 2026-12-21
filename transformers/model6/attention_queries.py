"""Isolate single pooling queries and restrict their access to selected rows."""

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
    # Mix complete projected outputs so only the chosen query is modified.
    features = net.vis_norm(p) + net.position

    def pool(mask=None):
        return net.pool(
            net.queries.expand(len(p), -1, -1),
            features,
            features,
            key_padding_mask=mask,
            need_weights=False,
        )[0]

    baseline = pool()

    def probe(name, alt, query):
        output = baseline.clone()
        output[:, query] = alt[:, query]
        handle = net.pool.register_forward_hook(lambda m, a, o: (output, None))
        try:
            evaluate(name)
        finally:
            handle.remove()

    W = net.pool.out_proj.weight
    orig = W.clone()
    for head in (5, 6, 8):
        try:
            W[:, 64 * (head - 1) : 64 * head].zero_()
            alt = pool()
        finally:
            W.copy_(orig)
        for q in range(3):
            probe(f'h{head}q{q+1}', alt, q)
    rows = torch.arange(300, device=p.device) // 20
    # Mask one head only by differencing full and head-ablated outputs, using
    # the same padding mask in each pass. The regional read and motion stay intact.
    for name, drop in [('edges', (rows == 0) | (rows == 14)), ('middle', (rows == 7) | (rows == 8))]:
        mask = drop[None].expand(len(p), -1)
        masked = pool(mask)
        try:
            W[:, 320:384].zero_()
            excluded = pool(mask)
            off = pool()
        finally:
            W.copy_(orig)
        probe(name + '_all', masked, slice(None))
        probe(name + '_h6q2', (off.float() + masked.float() - excluded.float()).to(off.dtype), 1)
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
    (OUT / 'queries.json').write_text(json.dumps(rows, allow_nan=False))
    for k in rows[0]:
        print(k, np.mean([r[k] for r in rows], 0))


if __name__ == '__main__':
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
