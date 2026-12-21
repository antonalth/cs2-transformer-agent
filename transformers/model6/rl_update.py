"""PPO on cached, frozen policy embeddings. Only the critic sees simulator observations."""

from copy import deepcopy
import json
import time

import torch
from torch import nn
import torch.nn.functional as F

from .handover_prepare import OUT


from .decoder import logp, kl


def gae(stats, value, gamma=0.99, lam=0.95):
    # Bootstrap the value at artificial time cuts. Zero all continuation at episode end.
    active = 1 - stats[:-1, :, 5]
    continuation = 1 - stats[1:, :, 5]
    delta = stats[..., 4].diff(dim=0) + gamma * continuation * value[1:] - value[:-1]
    result = torch.zeros_like(delta)
    tail = 0.0
    for t in reversed(range(len(delta))):
        tail = active[t] * (delta[t] + gamma * lam * continuation[t] * tail)
        result[t] = tail
    return result


def schedule(args, i):
    """Return simulator mode, decision count and whether to start at a simulator reset."""
    if args.starts == 'ramp':
        # Establish short feedback, then change to round resets. No artificial respawn.
        if i == 0:
            return 0, 32, True
        return (4 if i % 2 else 2), 16 * (5, 10, 20, 30)[min(i - 1, 3)], True
    return 0, args.steps, args.starts == 'fresh' or (args.starts == 'mix' and i % 2 == 1)


def fit(env, actor, reference, train, args, begin, rollout):
    torch.manual_seed(args.seed)
    head = deepcopy(reference).requires_grad_(True)
    if args.bias_only:
        head.requires_grad_(False)
        head.net[-1].bias.requires_grad_(True)
    if args.init_head:
        saved = torch.load(OUT / f'{args.init_head}.pt', map_location='cpu', weights_only=True)
        head.load_state_dict(saved['head'])
    width = head.net[0].in_features
    long_run = args.starts == 'ramp'
    players = 10 if long_run else 2
    gamma, lam = (0.999, 0.995) if long_run else (0.99, 0.95)
    critic = nn.Sequential(
        nn.Linear(width + 9 * players, 256), nn.SiLU(), nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 1)
    ).cuda()
    scale = torch.tensor([2000, 2000, 300, 180, 90, 1, 3, 100, 1] * players, device='cuda')
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.0)
    vopt = torch.optim.AdamW(critic.parameters(), lr=0.001)
    rng = torch.Generator(device='cuda').manual_seed(args.seed)
    t0 = time.monotonic()
    total = 0
    with (OUT / f'{args.name}.jsonl').open('w') as log:
        for i in range(args.updates):
            # Two matched start times. Shift from mostly late to mostly early.
            progress = i / max(1, args.updates - 1)
            ix = torch.randint(len(train[0]), (env.n,), generator=rng, device='cuda')
            coin = torch.rand(env.n, generator=rng, device='cuda')
            late = (coin < (1.0 - 0.9 * progress if args.curriculum else 1.0)).long()
            with torch.no_grad():
                mode, steps, fresh = schedule(args, i)
                if fresh:
                    env.reset((801000 if long_run else 201000) + i, mode)
                    actor.reset.fill_(True)
                    late.zero_()
                else:
                    begin(env, actor, train, ix, late, False)
                h, state, u, s, ticks = rollout(
                    env, actor, head, steps, args.sigma, args.temp, True, args.hold
                )
                x = torch.cat((F.layer_norm(h, (width,)), state[..., : 9 * players] / scale), -1)
                v = critic(x).squeeze(-1)
                adv = gae(s, v, gamma, lam)
                target = v[:-1] + adv
                used = ticks.any(-1).float()
                count = used.sum().clamp_min(1)

                def mean(y):
                    return (y * used).sum() / count

                adv = adv - mean(adv)
                adv = adv / (mean(adv.square()) + 1.0e-6).sqrt()
                h = h[:-1]
                prior = reference(h)
                old = head(h)
                initial = logp(old, u, args.sigma, args.temp, args.hold)
            for epoch in range(3):
                value = critic(x[:-1]).squeeze(-1)
                vl = mean((value - target).square())
                vopt.zero_grad(set_to_none=True)
                vl.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                vopt.step()

                new = head(h)
                logratio = ((logp(new, u, args.sigma, args.temp, args.hold) - initial) * ticks).sum(-1)
                if i == 0 and epoch == 0:
                    torch.testing.assert_close(logratio, torch.zeros_like(logratio))
                ratio = logratio.clamp(-20, 20).exp()
                gain = mean(torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv))
                moving = mean((kl(new, old, args.sigma, args.temp, args.hold) * ticks).sum(-1))
                anchor = mean((kl(new, prior, args.sigma, args.temp, args.hold) * ticks).sum(-1))
                loss = -gain + 0.2 * moving + args.anchor * (1.0 - progress) * anchor
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(head.parameters(), 0.5)
                opt.step()
            with torch.no_grad():
                post = head(h)
                change = mean((kl(post, old, args.sigma, args.temp, args.hold) * ticks).sum(-1))
                metrics = torch.stack(
                    [
                        count,
                        s[-1, :, 6].sum(),
                        s[-1, :, 7].sum(),
                        (s[-1, :, 4] - s[0, :, 4]).mean(),
                        vl,
                        change,
                        anchor,
                        mean(((ratio - 1).abs() > 0.2).float()),
                        late.float().mean(),
                    ]
                ).tolist()
            total += int(metrics[0])
            rec = dict(
                zip(
                    ('active', 'wins', 'losses', 'reward', 'value_mse', 'kl', 'bc_kl', 'clipped', 'late'),
                    metrics,
                )
            )
            if long_run:
                duration = (s[-1, :, 0] - s[0, :, 0]) / 64.0
                rec.update(
                    mode=mode,
                    horizon=steps / 16.0,
                    mean_duration=duration.mean().item(),
                    reached_cap=int((duration == steps / 16.0).sum()),
                    travel=s[-1, :, 1].mean().item(),
                    displacement=(s[-1, :, 8:10] - s[-1, :, 12:14]).norm(dim=-1).mean().item(),
                )
            rec.update(update=i + 1, decisions=total, seconds=time.monotonic() - t0, fresh=fresh)
            print(json.dumps(rec, allow_nan=False), file=log, flush=True)
            if i < 3 or (i + 1) % 16 == 0:
                print(rec)
    return head
