"""Fit pixel and frozen-patch enemy probes on identical simulator frames."""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .dm_local import Local, grid
from .handover_evaluate import VISION
from .student_data import encoder


@torch.no_grad()
def dataset(source, vision):
    # Distinct simulation seeds. Never split adjacent frames across sets.
    def load(i):
        data = torch.load(source / f'{i}.pt', mmap=True, weights_only=True)
        rgb = data['rgb'].flatten(0, 1)
        labels = data['labels'].flatten(0, 1).cuda()
        assert torch.equal((labels[..., 2] > 0).any(1), data['records'][..., 0].flatten().bool().cuda())
        if vision is None:
            return rgb.cuda(), labels
        out = torch.empty((len(rgb), 300, 384), dtype=torch.bfloat16, device='cuda')
        for batch, dst in zip(rgb.split(192), out.split(192)):
            dst.copy_(vision(batch.cuda()))
        return out, labels

    train = tuple(torch.cat(t) for t in zip(load(2), load(3)))
    return train, load(1), load(0)


def targets(head, y):
    # Same overlapping positives and within-cell offsets as Local.loss, no actions.
    offsets = (y[:, None, :, :2] - head.centers[None, :, None]) / head.stride
    dist = offsets.abs().amax(-1).masked_fill(y[:, None, :, 2] <= 0, 100.)
    nearest, idx = dist.min(-1)
    truth = y.gather(1, idx[..., None].expand(-1, -1, 4))
    expected = head.inputs((truth[..., :2] - head.centers) / head.stride, truth[..., 2:3])
    return nearest < .8, expected


class LinearProbe(Local):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(384, 4)
        del self.spatial

    def forward(self, patches):
        return self.project(patches).float()


def fit(kind, train, steps):
    x, y = train
    torch.manual_seed(7291)
    head = LinearProbe() if kind == 'linear' else Local(context=True, pixels=kind == 'rgb')
    del head.chunk, head.embed
    if kind == 'subpatch':
        head.stride = 8
        head.centers = grid(8)
        head.spatial[-1] = nn.Sequential(nn.Conv2d(64, 16, 1), nn.PixelShuffle(2))
    head.cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(head.parameters(), fused=True)
    visible = (y[..., 2] > 0).any(1).nonzero().flatten()
    rng = torch.Generator(device='cuda').manual_seed(1962)
    ids = torch.randint(len(y), (steps, 96), generator=rng, device='cuda')
    ids[:, :32] = visible[torch.randint(len(visible), (steps, 32), generator=rng, device='cuda')]
    for i, batch in enumerate(ids, 1):
        opt.param_groups[0]['lr'] = .0015 * min(1., i / 60, .1 + 4 * (steps-i) / steps)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = head(x[batch])
        pos, expected = targets(head, y[batch])
        sign = torch.where(pos, -out[..., 0], out[..., 0])
        cls = F.softplus(sign) * sign.sigmoid().square()
        loc = F.smooth_l1_loss(out[..., 1:], expected, beta=.1, reduction='none')
        loss = (cls + 2 * pos * loc.sum(-1)).sum() / pos.sum().clamp_min(1)
        loss.backward()
        nn.utils.clip_grad_norm_(head.parameters(), 3.)
        opt.step()
        if i % 500 == 0:
            print(kind, i, loss.item())
    return head.eval()


@torch.no_grad()
def predict(head, split):
    x, y = split
    out = []
    for batch in x.split(128):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            grid = head(batch)
        score, point = head.read(grid)
        out.append(torch.cat((score[:, None], point[:, :2]), 1))
    pred = torch.cat(out)
    assert pred.isfinite().all()
    return pred[:, 0], pred[:, 1:], y


def report(head, dev, test):
    logits, _, truth = predict(head, dev)
    cutoff = torch.quantile(logits[~(truth[..., 2] > 0).any(1)], .99)
    score, xy, y = predict(head, test)
    valid = y[..., 2] > 0
    visible = valid.any(1)
    dist = (xy[:, None] - y[..., :2]).norm(dim=-1).masked_fill(~valid, torch.inf).amin(1)
    hit = dist < 8
    detect = score > cutoff
    outside = visible & ~(valid & ((y[..., 0]-160).abs() < 32)).any(1)
    far = visible & ~(valid & (y[..., 2] < 1024)).any(1)
    correct_cell = (((xy[:, None] // 16) == (y[..., :2] // 16)).all(-1) & valid).any(1)

    def rate(mask, group):
        return round(mask[group].float().mean().item(), 5) if group.any() else None

    return dict(test=len(y), positives=int(visible.sum()), off_center=int(outside.sum()), far=int(far.sum()),
                top1_cell=rate(correct_cell, visible), within4=rate(dist < 4, visible),
                within8=rate(hit, visible), within16=rate(dist < 16, visible),
                off_center8=rate(hit, outside), far8=rate(hit, far),
                median_px=round(dist[visible].median().item(), 3),
                threshold=cutoff.item(), false_positive=rate(detect, ~visible),
                presence_recall=rate(detect, visible), precision8=rate(hit, detect),
                recall8=rate(hit & detect, visible))


def main(args):
    source = Path('/cache') / ('visual01' if args.mode == 'tdm' else 'visual_ffa01')
    cfg = json.loads((source / 'index.json').read_text())
    vision = None if args.input == 'rgb' else encoder(VISION)
    if vision is not None and args.input == 'current':
        ckpt = torch.load('/out/persistent/dm135_d/20.pt', weights_only=True, mmap=True, map_location='cpu')
        if 'vision' in ckpt:
            print('Max difference from stock', max((w - ckpt['vision'][k]).float().abs().max().item()
                  for k, w in vision.encoder.cpu().state_dict().items()))
            vision = encoder(VISION, weights=ckpt['vision'])
    train, dev, test = dataset(source, vision)
    result = dict(source=cfg, input=args.input, train=len(train[0]), dev=len(dev[0]), steps=args.steps)
    print(args.mode, args.input, 'loaded', result)
    for kind in (['rgb'] if vision is None else ['spatial', 'linear', 'subpatch']):
        head = fit(kind, train, args.steps)
        result[kind] = report(head, dev, test)
        print(args.mode, args.input, kind, result[kind])
    dest = Path('/out') / args.name
    dest.mkdir(exist_ok=True)
    with (dest / f'{args.mode}-{args.input}.json').open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', type=str)
    parser.add_argument('mode', choices=['tdm', 'ffa'])
    parser.add_argument('input', choices=['rgb', 'current', 'stock'])
    parser.add_argument('--steps', type=int, default=2000)
    args = parser.parse_args()
    if not args.name.isidentifier() or args.steps <= 0:
        parser.error('expected a simple run name and positive step count')
    main(args)
