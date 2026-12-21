"""Read-only attention attribution and matched interventions for Model6.1."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .handover_evaluate import MODEL, VISION
from .plan import pack
from .plan_score import metrics
from .policy import labels
from .seven_real import CACHE
from .student_train import load
from .wsd_data import Vision
from .wsd_motion import FusedMotion

OUT = Path('/out')
NAMES = ['current', 'previous', '2–3 frames', '0.25–1 s', '1–4 s', '4–16 s', '16+ s']
BINS = [0, 1, 2, 4, 16, 64, 256, 961]


def spatial(net, patches, trunk):
    """Pool across all 300 patches and independently within each 5x5 tile."""
    n = len(patches)
    f = net.vis_norm(patches) + net.position
    _, pool = net.pool(net.queries.expand(n, -1, -1), f, f, need_weights=True, average_attn_weights=False)
    read = net.regions
    q = read.q(trunk).view(n, 12, 2, 1, 64)
    k, v = read.kv(f).view(n, 3, 5, 4, 5, 2, 2, 64).transpose(2, 3).reshape(n, 12, 25, 2, 2, 64).unbind(3)
    w = (q * k.transpose(2, 3)).sum(-1).mul(0.125).softmax(-1)
    tiles = (w[..., None] * v.transpose(2, 3)).sum(-2).flatten(2)
    torch.testing.assert_close(tiles, read.read(trunk, f), rtol=0, atol=0)
    # Keep both regional heads separate. Each sums to 1 per tile.
    reg = w.transpose(1, 2).reshape(n, 2, 3, 4, 5, 5).transpose(3, 4).reshape(n, 2, 15, 20)
    return pool.float().view(n, 8, 3, 15, 20), reg.float()


def temporal(block, args, frames):
    """Reconstruct only the decision-query rows, with the original RoPE and causal mask."""
    x, cos, sin = args[:3]
    c = block.c
    qkv = block.qkv(block.norm(x)).unflatten(-1, (-1, c.dim)).transpose(1, 2)
    q, k, v = qkv.split((c.heads, c.kv, c.kv), 1)

    def rotate(t):
        a, b = t.chunk(2, -1)
        return torch.cat((a * cos - b * sin, b * cos + a * sin), -1).to(v.dtype)

    ix = frames * 4 + 3
    q = rotate(block.qnorm(q))[:, :, ix]
    k = rotate(block.knorm(k)).repeat_interleave(c.heads // c.kv, 1)
    delta = frames[:, None] - torch.arange(x.size(1) // 4, device=x.device)
    with torch.autocast('cuda', enabled=False):
        z = q.float() @ k.float().transpose(-1, -2) / c.dim**0.5
        att = z.view(c.heads, len(ix), -1, 4).masked_fill(delta[None, :, :, None] < 0, -torch.inf)
        att = att.flatten(-2).softmax(-1).unflatten(-1, (-1, 4))
    mass = att.sum(-1)
    parts = torch.stack(
        [(mass * ((delta >= lo) & (delta < hi))).sum(-1) for lo, hi in zip(BINS, BINS[1:])], -1
    )
    return parts.mean(1), mass[:, :, 0].mean(1), att.sum(-2).mean(1)


def trace(net, p, f):
    frames = torch.arange(480, 960, 8, device='cuda')
    temp, base = [], []

    def collect(layer, args):
        temp.append(temporal(layer, args, frames))

    handles = [b.register_forward_pre_hook(collect) for b in net.blocks]
    handles.append(net.final.register_forward_hook(lambda m, a, o: base.append(o)))
    try:
        h, tiles = net.features(p[None], f[None])
    finally:
        for handle in handles:
            handle.remove()
    trunk = base[0][0]
    region = net.regions.out(tiles.flatten(2))[0]
    motion = net.motion_proj(f[None])[0]
    torch.testing.assert_close(trunk + region + motion, h[0], rtol=0, atol=0)
    pool, reg = spatial(net, p[frames], trunk[frames])
    pooled = pool.mean((1, 2))
    peak = pool.flatten(-2).amax(-1).mean(0)
    arrays = dict(
        pool=pool.mean(0),
        reg=reg.mean(0),
        peak=peak,
        center=pooled[:, 5:10, 7:13].sum((1, 2)).mean(),
        edge=pooled[:, [0, -1]].sum((1, 2)).mean(),
        temporal=torch.stack([r[0] for r in temp]),
        first=torch.stack([r[1] for r in temp]),
        tokens=torch.stack([r[2] for r in temp]),
    )
    return h[0], trunk, region, motion, {k: v.cpu().numpy() for k, v in arrays.items()}


def evaluate(net, p, f, mouse, target):
    h, t, r, m, att = trace(net, p, f)
    settings = {
        'intact': h,
        'no_motion': t + r,
        'no_regions': t + m,
        'no_trunk_add': r + m,
        'stale_motion': t + r + m.roll(16, 0),
        'stale_regions': t + r.roll(16, 0) + m,
        'stale_visual': (t + r).roll(16, 0) + m,
        'no_global_flow': t + r + net.motion_proj(torch.cat([f[:, :-8], torch.zeros_like(f[:, -8:])], -1)),
        'no_grid_flow': t + r + net.motion_proj(torch.cat([torch.zeros_like(f[:, :-8]), f[:, -8:]], -1)),
    }
    for length in (1, 4, 16, 64):
        settings[f'context{length}'] = net.features(p.view(-1, length, 300, 384), f.view(-1, length, 440))[
            0
        ].reshape(len(p), -1)
    scores = {}
    for name, hidden in settings.items():
        pred = net.chunk.predict(hidden)
        row = metrics(pred[None, 476:], mouse[None, 476:], target[None, 476:])
        mask = torch.ones_like(mouse[480:, :, 0], dtype=torch.bool)
        row['loss'] = net.chunk.loss(hidden[480:], mouse[480:], target[480:], mask).item()
        act = pred[480:, :, 9] > 0
        true = target[480:, :, 9] > 0
        row.update(positive=int(act.sum()), human=int(true.sum()), hits=int((act & true).sum()))
        if not np.isfinite(row['turn_sign']):
            row['turn_sign'] = None
        scores[name] = row
    return scores, att


@torch.no_grad()
def main():
    clips = json.loads((CACHE / 'clips.json').read_text())
    net = load(MODEL).requires_grad_(False)
    vision = Vision(VISION, 631, 0, 0, motion_cls=FusedMotion)
    del vision.shared
    rows, att = [], []
    for i, c in enumerate(clips):
        with np.load(CACHE / c['file']) as z:
            rgb, mouse, keys = [torch.tensor(z[k], device='cuda') for k in ('rgb', 'mouse', 'keys')]
        vision.features(rgb)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            row, a = evaluate(net, *vision.local[:2], mouse, pack(labels(mouse, keys)))
        rows.append(row)
        att.append(a)
        if i % 12 == 0:
            print(i, row['intact'], flush=True)
    stats = {k: np.stack([b[k] for b in att]) for k in att[0]}
    np.testing.assert_allclose(stats['temporal'].sum(-1), 1, atol=1e-5)
    np.testing.assert_allclose(stats['pool'].sum((-1, -2)), 1, atol=0.005)
    np.savez(OUT / 'weights.npz', **stats)
    out = {
        'checkpoint': str(MODEL),
        'sha256': hashlib.sha256(MODEL.read_bytes()).hexdigest(),
        'bins': NAMES,
        'demos': [c['demo'] for c in clips],
        'rows': rows,
    }
    (OUT / 'metrics.json').write_text(json.dumps(out, allow_nan=False))
    for k in rows[0]:
        print(
            k,
            np.mean(
                [[r[k][key] for key in ('drift', 'movement', 'loss', 'turn_per_second')] for r in rows], 0
            ),
        )
    print('Attention by layer', stats['temporal'].mean((0, 2)))


if __name__ == '__main__':
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
