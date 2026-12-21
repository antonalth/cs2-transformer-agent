"""Paired repeats, negative controls and recorded-footage retention for PPO heads."""

import argparse
from copy import deepcopy
import json

import numpy as np
import torch

from .rl_pilot import (
    BATCH,
    BUILD,
    ASSET,
    Display,
    Renderer,
    StateArena,
    WORK,
    MODEL,
    VISION,
    OUT,
    compile_bridge,
    load,
    encoder,
    Features,
    read,
    bank,
    begin,
    rollout,
)
from .head_bench import CACHE, Vision, FusedMotion, labels, pack
from .plan_score import metrics
from .decoder import Decoder


class Control:
    def __init__(self, actor, mode):
        self.actor, self.mode, self.initial = actor, mode, None

    def decide(self):
        if self.mode == 'fixed':
            if self.initial is None:
                self.initial = self.actor.decide().clone()
            return self.initial
        h = self.actor.decide()
        return h.roll(23, 0) if self.mode == 'shuffle' else h


@torch.no_grad()
def recorded(net, heads, decoders, rank):
    vision = Vision(VISION, 631, 0, 0, motion_cls=FusedMotion)
    del vision.shared
    rows = {}
    clips = json.loads((CACHE / 'clips.json').read_bytes())
    for i in range(rank, len(clips), 4):
        with np.load(CACHE / clips[i]['file']) as z:
            rgb, mouse, keys = (torch.tensor(z[k], device='cuda') for k in ('rgb', 'mouse', 'keys'))
        vision.features(rgb)
        target = pack(labels(mouse, keys))
        rows[i] = {}
        patches, flow, _ = vision.local
        with torch.autocast('cuda', dtype=torch.bfloat16):
            h, _ = net.features(patches[None], flow[None])
        h = h[0]
        live = torch.ones_like(mouse[480:, :, 0], dtype=torch.bool)
        for name, head in heads.items():
            with torch.autocast('cuda', dtype=torch.bfloat16):
                pred = head.predict(h)
                loss = head.loss(h[480:], mouse[480:], target[480:], live)
            torch.cuda.manual_seed(61300 + i)
            sampled = decoders[name](head(h.float()))
            stats = dict(loss=loss.item())
            for prefix, act in (('', pred), ('sample_', sampled)):
                values = metrics(act[None, 476:], mouse[None, 476:], target[None, 476:])
                stats.update({prefix + k: v if np.isfinite(v) else None for k, v in values.items()})
            rows[i][name] = stats
    print('recorded', len(rows))
    return rows


@torch.no_grad()
def main(args):
    rank = args.rank
    net = load(MODEL).requires_grad_(False)
    for block in net.blocks:
        block.packed_decode = True
    heads = {'bc': net.chunk}
    decoders = {'bc': Decoder()}
    for name in [*args.heads, *args.real_only]:
        head = deepcopy(net.chunk)
        saved = torch.load(OUT / f'{name}.pt', map_location='cpu', weights_only=True)
        head.load_state_dict(saved['head'])
        decoders[name] = Decoder.from_checkpoint(saved)
        heads[name] = head
    if not args.skip_real:
        rows = recorded(net, heads, decoders, rank)
        (OUT / f'{args.name}-real{rank}.json').write_text(json.dumps(rows, allow_nan=False))
        torch.cuda.empty_cache()
    for name in args.real_only:
        del heads[name]
    bridge = compile_bridge()
    with Renderer(BUILD / 'libm6render.so', ASSET, 'de_dust2', BATCH, backend='optix') as r:
        env = StateArena(r, BUILD / 'libm6sim.so', vary=True)
        env.display = Display(r, WORK, mesh=True)
        env.check_state(6100)
        env.verify(6100)
        actor = Features(net, encoder(VISION), env.rgb)
        _, data = read(WORK / 'handover/duels.npz')
        dev = bank(env, bridge, data, 6100)
        result = {}
        for name, head in heads.items():
            modes = ['live', 'fixed', 'shuffle'] if name in args.controls else ['live']
            for mode in modes:
                for case in ('late', 'early', 'cold', 'native'):
                    rows = []
                    n = 256 if case == 'native' else len(dev[0])
                    for start in range(0, n, BATCH):
                        if case == 'native':
                            env.reset(53100 + rank * 1024 + start, 0)
                            actor.reset.fill_(True)
                        else:
                            ix = torch.arange(start, start + BATCH, device='cuda') % n
                            begin(env, actor, dev, ix, int(case == 'late'), case == 'cold')
                        torch.cuda.manual_seed(88311 + rank * 1024 + start)
                        d = decoders[name]
                        out = rollout(env, Control(actor, mode), head, 48, d.sigma, d.temp, hold=d.hold)
                        rows.append(out[: min(BATCH, n - start)])
                    key = f'{name}_{mode}_{case}'
                    a = torch.cat(rows).cpu().numpy()
                    assert np.isfinite(a).all() and not a[:, 7].any()
                    result[key] = a
                    print(key, a[:, 1:3].sum(0), 'reward %.4f' % a[:, 3].mean())
            np.savez(OUT / f'{args.name}-{rank}.npz', **result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('rank', type=int)
    parser.add_argument('--heads', nargs='+', default=['plain', 'anchor', 'reverse', 'both'])
    parser.add_argument('--controls', nargs='+', default=['bc', 'plain'])
    parser.add_argument('--skip-real', action='store_true')
    parser.add_argument('--real-only', nargs='+', default=[])
    with torch.cuda.stream(torch.cuda.Stream()):
        main(parser.parse_args())
