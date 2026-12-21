"""Frame-level spatial reads and 300 local texture-removal tests per example."""

import json
from dataclasses import replace
import numpy as np
import torch

from .attention_probe import CACHE, OUT, MODEL, VISION, load, spatial
from .motion import Motion
from .student_data import encoder
from .seven import WORK


def samples():
    # Saved close-loop samples contain exactly three seconds before the fork.
    for i, desc in ((76, 'Duel 1'), (4, 'Duel 2')):
        with np.load(WORK / 'handover' / f'example-{i}.npz') as z:
            yield desc + ' · takeover', np.concatenate((z['history'], z['warm'][:1]))
            yield desc + ' · 250 ms later', np.concatenate((z['history'], z['warm'][:5]))
    clips = json.loads((CACHE / 'clips.json').read_text())
    for i, frame in [(33, 945), (48, 775), (38, 618), (56, 922), (7, 778), (3, 743), (22, 906), (63, 619)]:
        with np.load(CACHE / clips[i]['file']) as z:
            yield clips[i]['map'][3:].capitalize() + f' · {frame/16:.2f} s', z['rgb'][: frame + 1]


def keys(block, args):
    x, cos, sin = args[:3]
    c = block.c
    qkv = block.qkv(block.norm(x)).unflatten(-1, (-1, c.dim)).transpose(1, 2)
    _, k, v = qkv.split((c.heads, c.kv, c.kv), 1)
    a, b = block.knorm(k).chunk(2, -1)
    return torch.stack((torch.cat((a * cos - b * sin, b * cos + a * sin), -1).to(v.dtype), v))


def effects(net, hidden):
    camera, left, forward, buttons = net.chunk(hidden)
    angle = camera.clamp(-30, 30).sum(-2)
    move = torch.stack((left.softmax(-1), forward.softmax(-1)), 2)
    prob = buttons[:, :, 5].sigmoid().mean(1)
    return angle, move, prob


def make_maps(net, encode, frames):
    rgb = torch.tensor(frames, device='cuda')
    t = len(rgb)
    motion = Motion('cuda', grid=True)
    p = torch.cat([encode(x).bfloat16() for x in rgb.split(64)])
    f = motion.clip(rgb)
    kv, dec = [], []

    def save(block, args):
        kv.append(keys(block, args))

    hooks = [b.register_forward_pre_hook(save) for b in net.blocks]
    hooks.append(net.final.register_forward_hook(lambda m, a, o: dec.append(o)))
    with torch.autocast('cuda', dtype=torch.bfloat16):
        try:
            h = net.features(p[None], f[None])[0][0, -1:]
        finally:
            for hook in hooks:
                hook.remove()
        pool, regional = spatial(net, p[-1:], dec[0][0, -1:])
        cache = torch.stack(kv)
        original = net.c
        net.c = replace(original, context=t)
        outputs = []
        # Perturb just the final input. Use each 16x16 square's own mean colour.
        # All previous K/V rows are identical across perturbations.
        try:
            for pos in torch.arange(-1, 300, device='cuda').split(32):
                n = len(pos)
                y = rgb[-1:].expand(n, -1, -1, -1).clone()
                blocks = y.view(n, 15, 16, 20, 16, 3).transpose(2, 3)
                ix = torch.arange(n, device='cuda')
                r, c = pos // 20, pos % 20
                local = blocks[ix, r, c]
                flat = local.float().mean((1, 2), keepdim=True).round().byte()
                blocks[ix, r, c] = torch.where((pos < 0)[:, None, None, None], local, flat)
                patches = encode(y).bfloat16()
                pair = torch.stack([rgb[-2:].narrow(0, 0, 1).expand_as(y), y], 1)
                flow = motion.clip(pair.flatten(0, 1))[1::2]
                saved = cache.expand(-1, -1, n, -1, -1, -1).contiguous()
                step = torch.full((n,), t - 1, device='cuda', dtype=torch.long)
                new = net.features(patches[:, None], flow[:, None], cache=(saved, step))[0][:, 0]
                fixed = new - net.motion_proj(flow) + net.motion_proj(f[-1:].expand(n, -1))
                outputs.append(torch.stack([new, fixed]))
        finally:
            net.c = original
        all_h = torch.cat(outputs, 1)
        ref = effects(net, h)
        out = {}
        for i, prefix in enumerate(('both', 'visual')):
            angle, move, prob = effects(net, all_h[i])
            err = (angle[0] - ref[0][0]).abs().max()
            assert (
                err < 0.6 and (move[0] - ref[1][0]).abs().max() < 0.04 and abs(prob[0] - ref[2][0]) < 0.04
            )
            out[prefix + '_turn'] = (angle[1:] - angle[:1]).abs().sum(1).reshape(15, 20)
            out[prefix + '_move'] = (move[1:] - move[:1]).abs().sum(-1).mean((1, 2)).reshape(15, 20) * 50
            out[prefix + '_press'] = (prob[1:] - prob[:1]).abs().reshape(15, 20) * 100
        out.update(
            pool=pool[0], regional=regional[0], angle=ref[0][0], prob=ref[2][0], err=err, image=rgb[-1]
        )
    return {k: v.float().cpu().numpy() for k, v in out.items()}


@torch.no_grad()
def main():
    net = load(MODEL).requires_grad_(False)
    vision = encoder(VISION)
    results = []
    for name, rgb in samples():
        row = make_maps(net, vision, rgb)
        print(
            name,
            'err',
            row['err'],
            'angle',
            row['angle'],
            'prob',
            row['prob'],
            'max change',
            *[round(float(row[k].max()), 3) for k in ('both_turn', 'both_move', 'both_press')],
            flush=True,
        )
        results.append(dict(name=name, **row))
    np.savez(OUT / 'maps.npz', **{k: np.stack([r[k] for r in results]) for k in results[0]})


if __name__ == '__main__':
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
