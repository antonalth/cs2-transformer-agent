"""Re-evaluate independent checkpoints on real one-minute POVs, including attention resets."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import numpy as np
import torch

from .index import digest
from .plan import pack
from .plan_score import metrics
from .policy import labels
from .seven import CONTEXTS, SharedVision
from .seven_real import CACHE, ROOT
from .student_train import load


def bootstrap(delta, demos):
    """Paired, resampling whole matches to retain correlation between clips."""
    _, ids = np.unique(demos, return_inverse=True)
    total = np.bincount(ids, weights=delta)
    n = np.bincount(ids)
    sample = np.random.default_rng(61).integers(len(n), size=(5000, len(n)))
    changes = total[sample].sum(1)/n[sample].sum(1)
    return dict(mean=float(np.mean(delta)), ci95=np.quantile(changes, [.025, .975]).tolist())


@torch.no_grad()
def score(args):
    rank = int(os.environ['LOCAL_RANK'])
    context = CONTEXTS[rank]
    torch.cuda.set_device(rank)
    folder = ROOT/'runs'/args.name
    manifest = (CACHE/'clips.json').read_bytes()
    clips = json.loads(manifest)
    logs = [json.loads(line) for line in (folder/f'context{context}.jsonl').read_text().splitlines()]
    if logs[-1]['stage'] != 'done' or logs[0]['index'] != digest((ROOT/'index.json').read_bytes()):
        raise ValueError('incomplete run or split mismatch')
    models = {step: load(folder/f'context{context}-step{step}.pt') for step in args.steps}
    if any(net.c.context != context*16 for net in models.values()):
        raise ValueError('wrong model context')
    rows = []
    results = defaultdict(list)
    vision = SharedVision(args.vision, 61, rank, 0)
    for clip in clips:
        with np.load(CACHE/clip['file']) as z:
            rgb, mouse, keys = (torch.tensor(z[k], device='cuda') for k in ('rgb', 'mouse', 'keys'))
        vision.features(rgb)
        target = pack(labels(mouse, keys))
        for step, net in models.items():
            for reset in ([context, 4] if context > 4 and step == args.steps[-1] else [context]):
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    pred = net(vision.local[0].view(-1, reset*16, 300, 384),
                               vision.local[1].view(-1, reset*16, 440)).reshape(960, 4, 11)
                # metrics skips four frames, leaving seconds 30 through 60.
                result = metrics(pred[None, 476:], mouse[None, 476:], target[None, 476:])
                # A stationary segment may have no large turns to score.
                if not np.isfinite(result['turn_sign']) and not (mouse[480:].abs() >= .5).any():
                    result['turn_sign'] = None
                results[step, reset].append(result)
    for (step, reset), values in results.items():
        avg = {key: float(np.mean([v[key] for v in values if v[key] is not None])) for key in values[0]}
        row = dict(stage='real60', context=context, step=step, reset=reset,
                   manifest=digest(manifest), clips=len(clips), **avg)
        if reset != context:
            row['intact_minus_reset'] = {
                k: bootstrap([a[k]-b[k] for a, b in zip(results[step, context], values, strict=True)],
                             [r['demo'] for r in clips]) for k in ('movement', 'drift')}
        rows.append(row)
        print(json.dumps(row, allow_nan=False))
    output = folder/f'real60-{context}.json'
    tmp = output.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(summary=rows, clips=[
        dict(step=s, reset=r, metrics=v) for (s, r), v in results.items()]), allow_nan=False))
    tmp.replace(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('vision', type=Path)
    parser.add_argument('name')
    parser.add_argument('--steps', nargs='+', type=int, required=True)
    args = parser.parse_args()
    if not args.name.isidentifier() or len(set(args.steps)) != len(args.steps):
        parser.error('invalid run or steps')
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    with torch.cuda.stream(torch.cuda.Stream()):
        score(args)
