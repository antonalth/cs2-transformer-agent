"""Fit and independently validate a visual patch readout on cached simulator examples."""
import argparse
import json
from pathlib import Path
import time

import torch

from .dm_local import Local
from .rl_dm_cache import limit
from .rl_pilot import OUT
from .rl_suite import digest
from .round_policy import checkpoint_path


def returns(records, horizon=4, kills_only=False):
    """Short success weight. Stop at respawn, including at the shard boundary."""
    immediate = (records[..., 1]/100 + records[..., 3]).clamp(0, 1)
    if kills_only:
        immediate = records[..., 3].clamp(0, 1)
    carry = 1-records[..., 4]
    reward = immediate.clone()
    for _ in range(horizon-1):
        reward[:-1] = immediate[:-1]+.8*carry[:-1]*reward[1:].clone()
    return reward.clamp(0, 1)


def refine(args):
    """Select successful native demonstrations more often. Add no inference cost."""
    if len(args.source) != 1:
        raise ValueError('refinement requires one source')
    limit(1600)
    torch.manual_seed(args.seed)
    dest = OUT/'persistent'/args.name
    dest.mkdir(exist_ok=False)
    state = torch.load(checkpoint_path(args.refine), map_location='cpu', weights_only=True)
    cfg = state['args'].copy()
    cfg.update(refine=args.refine, refinement=vars(args))
    (dest/'run.json').write_text(json.dumps(cfg, indent=2))
    head = Local(cfg.get('context', False), cfg.get('pixels', False)).cuda().eval()
    head.load_state_dict(state['head'])
    path = Path('/cache')/args.source[0]
    all_rows = []
    for i in range(1, json.loads((path/'index.json').read_text())['shards']):
        raw = torch.load(path/f'{i}.pt', mmap=True, weights_only=True)
        labels, rec = raw['labels'], raw['records']
        selected = (labels*labels[..., 3:4]).sum(-2)
        mask = selected[..., 3] > 0
        value = returns(rec, args.horizon, args.kills_only)
        all_rows.append((selected[mask], raw['actions'][mask], rec[..., 5][mask], value[mask]))
    points, actions, ticks, reward = [torch.cat(v).cuda() for v in zip(*all_rows)]
    inputs = head.inputs(points[:, :2], points[:, 2:3])
    live = torch.arange(4, device='cuda') < ticks[:, None]
    weights = 1+args.boost*reward
    ids = torch.multinomial(weights, args.steps*args.batch, replacement=True).view(args.steps, args.batch)
    print('Examples', len(points), 'success weight before and after', reward.mean().item(),
          reward[ids].mean().item())
    opt = torch.optim.AdamW([*head.chunk.parameters(), *head.embed.parameters()], lr=args.lr, fused=True)
    for i, batch in enumerate(ids, 1):
        opt.zero_grad(set_to_none=True)
        a = actions[batch]
        loss = head.chunk.loss(head.features(inputs[batch]), a[..., :2], a.long(), live[batch])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 2., error_if_nonfinite=True)
        opt.step()
        if i%500 == 0 or i == args.steps:
            print(i, loss.item())
    torch.save(dict(head=head.state_dict(), args=cfg, step=args.steps), dest/f'{args.steps}.pt')


def examples(names, pixels):
    samples, holdout = [], []
    expected = None
    for name in names:
        path = Path('/cache')/name
        info = json.loads((path/'index.json').read_text())
        if expected is None:
            expected = info['checkpoint_hash']
        if expected != info['checkpoint_hash'] or expected != digest(checkpoint_path(info['checkpoint'])):
            raise ValueError('incompatible vision encoder')
        for i in range(info['shards']):
            raw = torch.load(path/f'{i}.pt', mmap=True, weights_only=True)
            labels = raw.get('labels')
            if labels is None:
                labels = torch.load(path/f'labels-{i}.pt', weights_only=True)
            shard = tuple(t.flatten(0, 1) for t in (raw['rgb' if pixels else 'patches'], labels, raw['actions'],
                                                   raw['records'][..., 5]))
            (holdout if i == 0 else samples).append(shard)
    if not samples:
        raise ValueError('at least two shards required')
    train = tuple(torch.cat(t) for t in zip(*samples))
    return train, holdout, info['checkpoint']


@torch.no_grad()
def validate(head, held):
    head.eval()
    results = []
    for patches, labels, *_ in held:
        # Fixed subset from the first shard of each source, excluded from fitting.
        samples = []
        for batch in patches[::7].split(96):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                scores, point = head.read(head(batch.cuda()))
            samples.append(torch.cat((scores[:, None], point), -1).cpu())
        output = torch.cat(samples)
        truth = labels[::7]
        distance = (output[:, None, 1:3]-truth[..., :2]).norm(dim=-1)
        valid = truth[..., 2] > 0
        distance = distance.masked_fill(~valid, 1e4).amin(-1)
        present = valid.any(-1)
        outside = present & ~((truth[..., 0].sub(160).abs() < 16) & valid).any(-1)
        rows = {}
        for cutoff in (-1., 0., 1.):
            detected = output[:, 0] > cutoff
            close = detected & (distance < 8)
            def rate(mask, group):
                return round(float((mask & group).sum()/group.sum().clamp_min(1)), 3)
            rows[cutoff] = [rate(close, detected), rate(close, present), rate(close, outside),
                            rate(detected, ~present), round(float(distance[close].median()), 2) if close.any() else None]
        results.append(rows)
    head.train()
    return results


def train(args):
    limit(3100)
    torch.manual_seed(args.seed)
    dest = OUT/'persistent'/args.name
    dest.mkdir(exist_ok=False)
    data, held, parent = examples(args.source, args.pixels)
    cfg = dict(**vars(args), checkpoint=parent)
    (dest/'run.json').write_text(json.dumps(cfg, indent=2))
    head = Local(args.context, args.pixels).cuda()
    if args.pixels:
        head.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, fused=True)
    positives = torch.where(data[1][..., 3].any(-1))[0]
    start = time.monotonic()
    print('Training', data[0].shape, len(positives), 'visible examples.')
    with (dest/'train.jsonl').open('x') as log:
        for i in range(1, args.steps+1):
            opt.param_groups[0]['lr'] = args.lr*min(1., i/60, .1+4*(args.steps-i)/args.steps)
            ids = torch.randint(len(data[0]), (args.batch,))
            n = args.batch//3
            ids[:n] = positives[torch.randint(len(positives), (n,))]
            p, y, a, ticks = [x[ids].cuda() for x in data]
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = head(p)
            cls, loc, bc = head.loss(out, y, a, ticks)
            (cls+2*loc+bc).backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 3., error_if_nonfinite=True)
            opt.step()
            if i%100 == 0 or i in (1, args.steps):
                row = dict(step=i, loss=[round(x.item(), 3) for x in (cls, loc, bc)],
                           fps=round(args.batch*i/(time.monotonic()-start)))
                if i%500 == 0 or i == args.steps:
                    row['validation'] = validate(head, held)
                    torch.save(dict(head=head.state_dict(), args=cfg, step=i), dest/'pending.pt')
                    (dest/'pending.pt').replace(dest/f'{i}.pt')
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                print(row)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--source', nargs='+', default=['native01', 'disturbed01'])
    p.add_argument('--seed', type=int, default=716092)
    p.add_argument('--steps', type=int, default=2000)
    p.add_argument('--batch', type=int, default=192)
    p.add_argument('--lr', type=float, default=.0015)
    p.add_argument('--context', action='store_true')
    p.add_argument('--pixels', action='store_true')
    p.add_argument('--refine')
    p.add_argument('--boost', type=float, default=20.)
    p.add_argument('--horizon', type=int, default=4, choices=range(1, 17))
    p.add_argument('--kills-only', action='store_true')
    args = p.parse_args()
    if not (all(x.isidentifier() for x in [args.name]+args.source) and args.batch >= 3
            and args.steps > 0 and 0 < args.lr <= .1 and 0 <= args.boost <= 1000):
        p.error('supply simple identifiers and positive dimensions and learning rate')
    with torch.cuda.stream(torch.cuda.Stream()):
        (refine if args.refine else train)(args)
