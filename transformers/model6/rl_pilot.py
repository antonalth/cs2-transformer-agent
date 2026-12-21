"""Small on-policy experiments with frozen visual features and independent live episodes."""

import argparse
import json

import numpy as np
import torch

from .decoder import Decoder, execute
from .handover_evaluate import (
    BATCH,
    BUILD,
    ASSET,
    Display,
    Renderer,
    StateArena,
    WORK,
    MODEL,
    VISION,
    BITS,
    HISTORY,
    LEAD,
    OUT,
    compile_bridge,
    split_status,
    pack,
    labels,
    load,
    encoder,
    Actor,
)


class Features(Actor):
    def step(self):
        flow = self.motion.live(self.rgb, self.reset)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            p = self.vision(self.rgb).bfloat16()
            h, _ = self.model.features(p[:, None], flow, self.cache, self.reset)
        self.reset.zero_()
        return h[:, 0].float().contiguous()


def read(path):
    with np.load(path) as z:
        return json.loads(str(z['info'])), [z[k] for k in ('scene', 'hud', 'status', 'mouse', 'buttons')]


@torch.no_grad()
def bank(env, bridge, data, seed, *, prefixes=None):
    """Prepare the pilot pair or branch after each requested human prefix (frames)."""
    r = env.renderer
    output = []
    n = len(data[0])
    for start in range(0, n, BATCH):
        ix = np.minimum(np.arange(start, start + BATCH), n - 1)
        scene, hud, status, mouse, buttons = (x[ix] for x in data)
        source = torch.empty_like(r.env)
        frames = []
        # Render the preceding 4 frames, using a longer prefix for velocity initialization.
        for i in range(0, BATCH, BATCH // 8):
            sl = np.s_[i : i + BATCH // 8, HISTORY - 7 : HISTORY + 1]
            extra, items = split_status(torch.tensor(hud[sl], device='cuda'))
            batch = r(torch.tensor(scene[sl], device='cuda').flatten(0, 1), sequence=8, items=items)
            rgb = env.display(batch, extra=extra).unflatten(0, (-1, 8))
            frames.append(rgb[:, 3:7])
            source[i : i + BATCH // 8].copy_(r.env[7::8])
        env.reset(seed + start, 0)
        state, src = r.env.cpu(), source.cpu()
        assert status.flags.c_contiguous and status.dtype == np.int32 and status.shape == (BATCH, 10, 11)
        rc = bridge(state.data_ptr(), src.data_ptr(), status.ctypes.data, BATCH, state.size(1))
        if rc:
            raise ValueError(f'bridge failed {rc}')
        r.env.copy_(state)
        before = (r.env.clone(), env.stats.clone(), torch.cat(frames))
        lead = max(prefixes) if prefixes else LEAD
        if mouse.shape[1] < HISTORY + lead:
            raise ValueError('incomplete human prefix')
        raw = torch.tensor(mouse[:, HISTORY : HISTORY + lead], device='cuda')
        bits = ((buttons[:, HISTORY : HISTORY + lead, :, None] >> np.asarray(BITS, np.uint64)) & 1).astype(
            bool
        )
        keys = pack(labels(raw, torch.from_numpy(bits).cuda()))[..., 2:]
        images, branches = [], {}
        for t, u in enumerate(torch.cat([raw, keys], -1).unbind(1), 1):
            images.append(env.view().clone())
            env.advance(u.contiguous())
            if prefixes and t in prefixes:
                branches[t] = (r.env.clone(), env.stats.clone())
        if prefixes:
            output.append((branches, torch.stack(images, 1)))
            continue
        after = (r.env.clone(), env.stats.clone(), torch.stack(images, 1))
        output.append([torch.stack(pair, 1) for pair in zip(before, after)])
    if prefixes:
        history = torch.cat([x[1] for x in output])[:n]
        return {
            t: (
                torch.cat([x[0][t][0] for x in output])[:n],
                torch.cat([x[0][t][1] for x in output])[:n],
                history[:, :t],
            )
            for t in prefixes
        }
    return tuple(torch.cat(parts)[:n] for parts in zip(*output))


def begin(env, actor, data, ix, late, cold):
    state, stats, frames = (x[ix, late] for x in data)
    env.renderer.env.copy_(state)
    env.stats.copy_(stats)
    actor.reset.fill_(True)
    if not cold:
        for image in frames.unbind(1):
            env.rgb.copy_(image)
            actor.decide()


@torch.no_grad()
def rollout(env, actor, head, steps, sigma, temp, train=False, hold="none"):
    decoder = Decoder(sigma, temp, hold)
    hist, states, actions, stats = [], [], [], [env.stats.clone()]
    for _ in range(steps):
        env.view()
        h = actor.decide()
        if train:
            hist.append(h.clone())
            states.append(env.observe()[:, :90].clone())
        u = decoder.draw(head(h))
        actions.append(u)
        # Keep the unclipped sample as the latent action for likelihood ratios.
        env.advance(execute(u))
        stats.append(env.stats.clone())
    u, s = torch.stack(actions), torch.stack(stats)
    tick = torch.arange(4, device='cuda') < s[..., 0].diff(dim=0).unsqueeze(-1)
    if train:
        env.view()
        hist.append(actor.decide().clone())
        states.append(env.observe()[:, :90].clone())
        return torch.stack(hist), torch.stack(states), u, s, tick
    u = execute(u) * tick[..., None]
    duration = tick.sum((0, 2))
    return torch.stack(
        (
            duration,
            s[-1, :, 6],
            s[-1, :, 7],
            s[-1, :, 4] - s[0, :, 4],
            u[..., :2].abs().sum((0, 2, 3)),
            u[..., 9].sum((0, 2)),
            (u[..., 2:4] != 0).any(-1).sum((0, 2)),
            s[0, :, 5],
        ),
        -1,
    )


@torch.no_grad()
def evaluate(env, actor, head, dev, args, tag):
    results = {}
    for case in ('late', 'early', 'cold', 'native'):
        for t in (0.0, args.temp):
            rows = []
            for start in range(0, (args.native if case == 'native' else len(dev[0])), BATCH):
                if case == 'native':
                    env.reset(47200 + start, 0)
                    actor.reset.fill_(True)
                    count = BATCH
                else:
                    count = min(BATCH, len(dev[0]) - start)
                    ix = torch.arange(start, start + BATCH, device='cuda').clamp_max(len(dev[0]) - 1)
                    begin(env, actor, dev, ix, int(case == 'late'), case == 'cold')
                # Same random numbers in every arm and at every checkpoint.
                torch.cuda.manual_seed(args.eval_seed + start)
                rows.append(
                    rollout(env, actor, head, 48, args.sigma, t, hold=args.hold if t else "none")[:count]
                )
            key = case + ('_sample' if t else '_greedy')
            a = torch.cat(rows).cpu().numpy()
            assert np.isfinite(a).all() and not a[:, 7].any()
            results[key] = a
            print(
                tag,
                key,
                len(a),
                'W,L',
                a[:, 1:3].sum(0),
                'reward %.4f' % a[:, 3].mean(),
                'input fraction %.4f' % (a[:, 5].sum() / a[:, 0].sum()),
            )
    np.savez(OUT / f'{args.name}-{tag}.npz', **results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('--sigma', type=float, default=0.16)
    parser.add_argument('--temp', type=float, default=1.0)
    parser.add_argument('--hold', choices=('none', 'move', 'all'), default='none')
    parser.add_argument('--native', type=int, default=256)
    parser.add_argument('--eval-seed', type=int, default=14203)
    parser.add_argument('--seed', type=int, default=7611)
    parser.add_argument('--updates', type=int, default=0)
    parser.add_argument('--anchor', type=float, default=0.0)
    parser.add_argument('--curriculum', action='store_true')
    parser.add_argument('--starts', choices=('late', 'mix', 'fresh', 'ramp'), default='late')
    parser.add_argument('--init-head')
    parser.add_argument('--skip-eval', action='store_true')
    parser.add_argument('--bias-only', action='store_true')
    parser.add_argument('--lr', type=float, default=3e-5)
    parser.add_argument('--steps', type=int, default=24)
    args = parser.parse_args()
    if args.skip_eval and not args.updates:
        parser.error('skip-eval requires training')
    if args.starts == 'ramp' and args.updates < 5:
        parser.error('ramp requires at least 5 updates')
    if args.init_head and (not args.init_head.isidentifier() or args.init_head == args.name):
        parser.error('invalid input head or output name collision')
    if args.curriculum and args.starts != 'late':
        parser.error('reverse curriculum needs demonstration starts')
    if not args.name.isidentifier():
        parser.error('choose an identifier for the experiment')
    assert args.native > 0 and args.native % BATCH == 0 and args.temp > 0 and args.sigma > 0
    print(args)
    bridge = compile_bridge()
    torch.manual_seed(args.seed)
    net = load(MODEL).requires_grad_(False)
    for block in net.blocks:
        block.packed_decode = True
    with Renderer(BUILD / 'libm6render.so', ASSET, 'de_dust2', BATCH, backend='optix') as r:
        env = StateArena(r, BUILD / 'libm6sim.so', vary=True)
        env.display = Display(r, WORK, mesh=True)
        env.check_state(6100)
        env.verify(6100)
        with torch.no_grad():
            actor = Features(net, encoder(VISION), env.rgb)
            dev_info, data = read(WORK / 'handover/duels.npz')
            if not args.skip_eval:
                dev = bank(env, bridge, data, 6100)
        if args.updates:
            from .rl_update import fit

            train_info, data = read(OUT / 'train.npz')
            assert not {x['series'] for x in train_info}.intersection(x['series'] for x in dev_info)
            train = bank(env, bridge, data, 42100)
            print('train', len(train_info), 'already ended', train[1][..., 5].sum().item())
            head = fit(env, actor, net.chunk, train, args, begin, rollout)
            torch.save(dict(head=head.state_dict(), args=vars(args)), OUT / f'{args.name}.pt')
        else:
            head = net.chunk
        if not args.skip_eval:
            evaluate(env, actor, head, dev, args, args.updates)
        print('peak GB', torch.cuda.max_memory_allocated() / 1e9)


if __name__ == '__main__':
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
