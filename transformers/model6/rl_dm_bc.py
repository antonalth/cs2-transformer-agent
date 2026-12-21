"""Adapt the existing pixel policy to simulator demonstrations, with frozen DINO."""
import argparse
import json
import math
from pathlib import Path
import time

import torch
from torch import nn

from .dm_curriculum import DEFAULT_SEATS, LEVELS
from .rl_dm_cache import limit
from .rl_pilot import MODEL, OUT, load
from .rl_suite import digest
from .round_policy import checkpoint_path


def masks(reset):
    length = reset.shape[1]
    tick = torch.arange(length, device=reset.device)
    position = tick - torch.where(reset, tick, 0).cummax(dim=1).values
    group = reset.long().cumsum(1)
    same = group[:, :, None] == group[:, None, :]
    return same.repeat_interleave(4, 1).repeat_interleave(4, 2).tril()[:, None], position


def dataset(source):
    path = Path('/cache')/source
    info = json.loads((path/'index.json').read_text())
    if digest(checkpoint_path(info['checkpoint'])) != info['checkpoint_hash']:
        raise ValueError('vision checkpoint has changed')
    shards = [torch.load(path/f'{i}.pt', map_location='cpu', mmap=True, weights_only=True)
              for i in range(info['shards'])]
    return info, {k: torch.cat([s[k].transpose(0, 1) for s in shards]) for k in shards[0]}


def sample(data, size, steps):
    lanes, frames = data['reset'].shape
    ids = torch.randint(lanes, (size, 1))
    offsets = torch.randint(frames-steps+1, (size, 1)) + torch.arange(steps)
    return {k: v[ids, offsets].cuda() for k, v in data.items()}


def objective(net, batch, navigation=False):
    packed = masks(batch['reset'])
    with torch.autocast('cuda', dtype=torch.bfloat16):
        h = net.observe(batch['patches'], None, None, motion=batch['flow'], packed=packed)
    target = batch['actions']
    live = torch.arange(4, device='cuda') < batch['records'][..., 5:6]
    if navigation:
        # Keep the observation history intact. The local readout handles visible
        # encounters, so fit this branch only where it normally controls play.
        live &= batch['records'][..., :1] == 0
    return net.chunk.loss(h.float(), target[..., :2], target.long(), live)


def train(args):
    limit(4900)
    torch.manual_seed(args.seed)
    dest = OUT/'persistent'/args.name
    dest.mkdir(exist_ok=False)
    info, data = dataset(args.source)
    parent = torch.load(checkpoint_path(info['checkpoint']), weights_only=True, map_location='cpu')
    model = load(MODEL).requires_grad_(True).eval()
    model.load_state_dict(parent['policy'])
    cfg = dict(**vars(args), checkpoint=info['checkpoint'], fixed_dm=True, arm='dm_bc', level='medium',
               dm_seats=DEFAULT_SEATS, dm_spacing=LEVELS[1][0], dm_reaction=LEVELS[1][1], radius=0)
    (dest/'run.json').write_text(json.dumps(dict(args=cfg, source=info), indent=2))
    opt = torch.optim.AdamW([
        dict(params=[p for k,p in model.named_parameters() if not k.startswith('chunk.')], lr=args.lr),
        dict(params=model.chunk.parameters(), lr=args.head_lr)], weight_decay=.01, fused=True)
    count = args.batch * args.length
    start = time.monotonic()
    print('Loaded', data['patches'].shape, 'from', info)
    with (dest/'train.jsonl').open('x') as log:
        for i in range(1, args.steps+1):
            ratio = min(1., i/40, .1+.9*(args.steps-i)/max(1, args.steps*.2))
            for group, base in zip(opt.param_groups, (args.lr, args.head_lr)):
                group['lr'] = base*ratio
            batch = sample(data, args.batch, args.length)
            opt.zero_grad(set_to_none=True)
            loss = objective(model, batch, args.navigation)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            if i == 1 or i%50 == 0 or i == args.steps:
                row = dict(step=i, loss=float(loss.detach()), norm=float(norm),
                           fps=round(count*i/(time.monotonic()-start), 1))
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                print(row)
            if i == args.steps or (not args.last_only and i == args.steps//2):
                snapshot = dict(policy=model.state_dict(), vision=parent['vision'], args=cfg,
                                decisions=count*i, update=i, provenance=info)
                torch.save(snapshot, dest/'pending.pt')
                (dest/'pending.pt').replace(dest/f'{count*i}.pt')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--source', default='native01')
    p.add_argument('--seed', type=int, default=714231)
    p.add_argument('--steps', type=int, default=800)
    p.add_argument('--batch', type=int, default=12)
    p.add_argument('--length', type=int, default=16)
    p.add_argument('--lr', type=float, default=8e-5)
    p.add_argument('--head-lr', type=float, default=3e-4)
    p.add_argument('--navigation', action='store_true')
    p.add_argument('--last-only', action='store_true')
    args = p.parse_args()
    if not (args.name.isidentifier() and args.source.isidentifier() and min(args.steps, args.batch,
            args.length, args.lr, args.head_lr) > 0 and math.isfinite(args.lr + args.head_lr)):
        p.error('supply simple identifiers and positive dimensions and learning rates')
    with torch.cuda.stream(torch.cuda.Stream()):
        train(args)
