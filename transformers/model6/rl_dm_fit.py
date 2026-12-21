"""Reward-weighted policy improvement on frozen features from live solo games."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .dm_local import Local
from .rl_dm_cache import limit
from .rl_dm_motion import ROOT, histogram, rewards, style_table, windows
from .rl_dm_routes import load_routes
from .rl_suite import digest
from .round_policy import checkpoint_path
from .teacher import Chunk


def discounted(value, death, gamma):
    out = value.copy()
    for t in range(len(out)-2, -1, -1):
        out[t] += (1-death[t])*gamma*out[t+1]
    return out


def read(names, checkpoint, routes, style, paths, delegated=False):
    support = load_routes()
    runs, seeds = [], set()
    for name in names:
        root = ROOT/name
        cfg = json.loads((root/'run.json').read_text())
        if not (cfg['solo'] and cfg['fit_data'] and cfg['checkpoint_hash'] == checkpoint
                and cfg['local'] is None and (root/'score.json').exists()):
            raise ValueError('incompatible training trajectories')
        for seed in cfg['seeds']:
            if seed in seeds:
                raise ValueError('duplicate training seed')
            seeds.add(seed)
            with np.load(root/f'{seed}.npz') as raw:
                pose, rec, sig = raw['positions'], raw['records'], raw['signals']
            f, valid = windows(pose, rec, sig[..., 3])
            runs.append((name, seed, pose, rec, sig, cfg, histogram(f[valid])))
    table = style_table(sum(r[-1] for r in runs))
    rows = []
    for name, seed, pose, rec, sig, cfg, _ in runs:
        h, point, action = torch.load(Path('/cache')/name/f'{seed}.pt', weights_only=True)
        np.testing.assert_array_equal(action[:, :, 0, 2:4].numpy(), sig[..., 1:3])
        route, human = rewards(pose, rec, sig[..., 3], table, support, paths=paths, edges=routes)
        death = rec[..., 4]
        score = .5*rec[..., 1]/100 + rec[..., 3] - .65*death
        # The local branch sees short feedback. Navigation gets time to reach a new area.
        walk = discounted(route + style*human/16 + .3*score, death, .956)
        near = discounted(score, death, .76)
        local = sig[..., 0] > cfg['threshold']
        if delegated and cfg.get('gate') is not None:
            # The recurrent branch issued the movement in distant encounters.
            local &= point[..., 2].numpy() <= cfg['gate'][0]
        future = np.where(local, near, walk)
        rows.append((h, point, action, *(torch.from_numpy(a) for a in (rec[..., 5], local, future))))
    return [torch.cat([x.flatten(0, 1) for x in group]) for group in zip(*rows)], sorted(seeds)


def fit(head, visual, actions, ticks, returns, temp, scale, steps, local):
    # Freeze all other projections, including the continuous camera. Optimize
    # only discrete controls on top of fixed visual embeddings. A held key is
    # one choice, regardless of how many simulation ticks actually executed it.
    with torch.no_grad():
        x = head.net[:2](visual)
        reference = head.net[2](x).reshape(-1, 4, 15)/temp
        weights = (scale*returns).clamp(-3, 5).exp()
        weights /= weights.mean()
    layer = head.net[2]
    opt = torch.optim.AdamW(layer.parameters(), lr=.001, weight_decay=0., fused=True)
    mask = torch.arange(4, device=x.device) < ticks[:, None]
    ids = torch.randint(len(x), (steps, 2048), device=x.device)
    # Anchor the sampled action update with the original policy distribution.
    for index in ids:
        pred = layer(x[index]).reshape(-1, 4, 15)/temp
        old, a = reference[index], actions[index]
        w = weights[index]
        loss = 0.
        for axis in (2, 3):
            off = 2+3*(axis-2)
            col = slice(off, off+3)
            log = F.log_softmax(pred[:, 0, col], -1)
            target = F.one_hot(a[:, 0, axis].long(), num_classes=3).float()
            loss = loss - ((w[:, None]*target+.4*old[:, 0, col].softmax(-1))*log).sum(-1).mean()
        if local:
            flags = pred[:, :, 8:]
            bce = F.binary_cross_entropy_with_logits
            binary = w[:, None, None]*bce(flags, a[:, :, 4:], reduction='none')
            binary += .4*bce(flags, old[:, :, 8:].sigmoid(), reduction='none')
            loss = loss + (binary.sum(-1)*mask[index]).sum()/mask[index].sum().clamp_min(1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    print('local' if local else 'navigation', len(x), 'samples, effective fraction',
          round(1./float(weights.square().mean()), 3), 'loss', float(loss.detach()))
    if not torch.isfinite(loss):
        raise ValueError('invalid policy fit')


def main(args):
    if not args.cpu:
        limit(7800)
    device = 'cpu' if args.cpu else 'cuda'
    torch.manual_seed(741702)
    root = ROOT/args.name
    root.mkdir(exist_ok=False)
    path = checkpoint_path(args.checkpoint)
    data, seeds = read(args.sources, digest(path), args.routes, args.style, args.paths, args.delegated)
    h, point, action, ticks, local, future = data
    saved = torch.load(path, weights_only=True, map_location='cpu')
    dm = saved['dm']
    for near in (False, True):
        idx = local == near
        if near:
            if not args.local:
                continue
            state = dm['local']['head']
            net = Local(pixels=True).to(device)
            net.load_state_dict(state)
            with torch.no_grad():
                visual = net.features(point[idx].to(device))
            head = net.chunk
        else:
            state = saved['policy']
            head = Chunk(h.shape[-1]).to(device)
            head.load_state_dict({k[6:]:v for k, v in state.items() if k.startswith('chunk.')})
            visual = h[idx].to(device).float()
        fit(head, visual, action[idx].to(device), ticks[idx].to(device), future[idx].to(device),
            dm['local_temp' if near else 'temp'], args.local if near else args.walk, args.steps, near)
        for k, v in head.net[2].state_dict().items():
            state['chunk.net.2.'+k] = v.cpu()
    if not args.delegated:
        dm['steering'] = dict(smooth=args.smooth, drive=0., persist=0.)
    dm['fit'] = dict(**vars(args), seeds=seeds)
    (root/'run.json').write_text(json.dumps(dm['fit'], indent=2))
    torch.save(saved, root/'pending.pt')
    (root/'pending.pt').replace(root/f'{args.steps}.pt')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--checkpoint', default='ffa70_chosen/153600')
    p.add_argument('--sources', nargs='+', default=['dm74_walk','dm74_calm','dm74_fast','dm74_rapid'])
    p.add_argument('--steps', type=int, default=450)
    p.add_argument('--walk', type=float, default=2.)
    p.add_argument('--routes', type=float, default=.7)
    p.add_argument('--paths', type=float, default=0.)
    p.add_argument('--style', type=float, default=1.)
    p.add_argument('--local', type=float, default=3.)
    p.add_argument('--cpu', action='store_true')
    p.add_argument('--delegated', action='store_true', help='movement-only fit including delegated decisions')
    p.add_argument('--smooth', type=float, default=3.)
    args = p.parse_args()
    if args.delegated and args.local:
        p.error('use --local 0 for a delegated movement fit')
    if not all(name.isidentifier() for name in [args.name, *args.sources]) or args.steps <= 0:
        p.error('supply simple names and a positive step count')
    if not (0 <= args.smooth <= 100 and all(0 <= v <= 100 for v in
            [args.walk, args.routes, args.paths, args.style, args.local])):
        p.error('weights must be between 0 and 100')
    main(args)
