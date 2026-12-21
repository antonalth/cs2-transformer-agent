"""Offline-only diagnostic. Replace each prior tick with the true prior or with idle."""
import argparse
import json
from pathlib import Path

import torch

from .action_heads import categorical, make
from .loop import controls
from .plan_score import metrics


@torch.no_grad()
def probe(root):
    rows = sorted(v for r in range(4) for v in torch.load(
        root/f'real{r}.pt', map_location='cpu', weights_only=True))
    h, mouse, target = [torch.stack(xs)[:, 475:] for xs in list(zip(*rows))[1:]]
    prior = torch.cat((mouse[:, :-1, -1], target[:, :-1, -1, 2:]), -1)
    results = []
    for arm in ('C', 'D'):
        state = torch.load(root/f'{arm}.pt', map_location='cpu', weights_only=True)
        head = make(arm).eval()
        head.load_state_dict(state['head'])
        for source in ('human', 'idle'):
            past = prior if source == 'human' else torch.zeros_like(prior)
            if arm == 'D':
                past = categorical(past)
            out = []
            for features, last in zip(h[:, 1:].flatten(0, 1).split(512),
                                      past.flatten(0, 1).split(512), strict=True):
                # Causality makes these four outputs identical to the first
                # four of the full 16-tick plan up to floating point noise.
                plan = head.generate(features, last, last[:, None, :][:, :0], length=4)
                out.append(controls(plan, True) if arm == 'D' else plan)
            pred = torch.cat(out).unflatten(0, past.shape[:2])
            # As in the benchmark, skip four frames, scoring the last 30 seconds.
            per_clip = [metrics(x[None], y[None], t[None]) for x, y, t in
                        zip(pred, mouse[:, 1:], target[:, 1:], strict=True)]
            m = {k: torch.tensor([v[k] for v in per_clip]).nanmean().item() for k in per_clip[0]}
            result = dict(arm=arm, prior=source, sha=state['sha'], **m)
            print(json.dumps(result, allow_nan=False), flush=True)
            results.append(result)
    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    args = p.parse_args()
    if not args.name.isidentifier():
        p.error('invalid run name')
    root = Path('/work/heads')/args.name
    (root/'probe.json').write_text(json.dumps(probe(root), allow_nan=False, indent=2))
