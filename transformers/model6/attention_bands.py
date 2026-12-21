"""Replace equal-area bands of pixels before encoding, and isolate the motion path."""

import json
import numpy as np
import torch

from .attention_probe import CACHE, OUT, MODEL, VISION, FusedMotion, Vision, load, labels, pack, metrics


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
        target = pack(labels(mouse, keys))
        row = {}

        def evaluate(name, p, f):
            pred = net(p[None], f[None])[0]
            m = metrics(pred[None, 476:], mouse[None, 476:], target[None, 476:])
            row[name] = [m['drift'], m['movement'], m['turn_per_second']]

        with torch.autocast('cuda', dtype=torch.bfloat16):
            vision.features(rgb)
            p, f = [a.clone() for a in vision.local[:2]]
            evaluate('intact', p, f)
            for name in ('edges', 'middle'):
                changed = rgb.clone()
                if name == 'edges':
                    changed[:, :16] = rgb[:, 16:32].flip(1)
                    changed[:, 224:] = rgb[:, 208:224].flip(1)
                else:
                    changed[:, 112:128] = rgb[:, 96:112].flip(1)
                    changed[:, 128:144] = rgb[:, 144:160].flip(1)
                vision.features(changed)
                pp, ff = vision.local[:2]
                evaluate(name + '_visual', pp, f)
                evaluate(name + '_motion', p, ff)
                evaluate(name + '_both', pp, ff)
        rows.append(row)
        if i % 12 == 0:
            print(i, flush=True)
    (OUT / 'bands.json').write_text(json.dumps(rows, allow_nan=False))
    for k in rows[0]:
        print(k, np.mean([r[k] for r in rows], 0))


if __name__ == '__main__':
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
