"""Use the client profiles and paired starts for a held-out simulator check."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from model6.dm_transfer import Transfer
from model6.rl_dm_cache import environment
from model6.rl_dm_score import TEAM_BUILD, Renderer, ASSET
from model6.team_env import activity
from policy import Policy


def trial(env, policy, seed, profile, seconds, save=None, *, fixed_delay=None, gain=1., motion=None):
    env.start(seed)
    policy.reset()
    policy.rng.manual_seed(10000+seed)
    transfer = Transfer(env, 1, 1, seed, profile)
    history = []
    trajectory = []
    start = time.monotonic()
    for t in range(seconds*16):
        reset = policy.actor.reset.clone()
        transfer.spawn(reset)
        if fixed_delay is not None:
            transfer.delay.fill_(fixed_delay)
        env.project()
        before = env.select(env.scan(contact=True))
        transfer.view()
        if t==0:
            ids = transfer.labels[:,0].cpu().tolist()
            assert ids == [4,1,6,16]*(env.n//4), ids
            if save:
                Image.fromarray(np.concatenate(env.rgb[:4].cpu().numpy(), axis=1)).save(save)
        plan = policy.decide()
        if gain!=1.:
            plan = plan.clone()
            plan[..., :2] *= gain
        played = transfer.execute(plan, reset)
        if motion is not None:
            trajectory.append(torch.cat((before[:,0,:5], played[:,0,[2,3,9]]), -1))
        event = env.play(played)
        after = env.select(env.scan())
        stats = activity(before, after, event[:,None])[:,0]
        history.append(stats)
        policy.actor.reset.copy_(event[:,7]==0)
        env.reset_done()
    seen, dealt, hurt, kills, deaths, ticks = torch.stack(history).sum(0).T.cpu().numpy()
    elapsed = time.monotonic()-start
    _, _, counts = transfer.finish(torch.stack(history)[...,5])
    d, capable, scoped, requests, correct, starts, lives = counts.tolist()
    if motion is not None:
        np.savez_compressed(motion, trajectory=torch.stack(trajectory).cpu().numpy(),
                            records=torch.stack(history).cpu().numpy())
    return dict(seed=seed, profile=profile, worlds=env.n, seconds=seconds, fixed_delay=fixed_delay, gain=gain,
                kills=kills.tolist(), deaths=deaths.tolist(), damage=dealt.tolist(),
                total_k=int(kills.sum()), total_d=int(deaths.sum()), total_damage=int(dealt.sum()),
                fps=round(env.n*seconds*16/elapsed,1), delay_ticks=d/(env.n*seconds*16),
                scoped=scoped, secondary=requests, on_scopable=correct)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--save', required=True)
    parser.add_argument('--profiles', nargs='+', choices=['matched','latency','visual','both'], default=['both'])
    parser.add_argument('--seeds', type=int, nargs='+', default=[81011,92117,93511,97037])
    parser.add_argument('--seconds', type=int, default=30, choices=range(1,61))
    parser.add_argument('--fixed-delay', type=int, choices=range(6))
    parser.add_argument('--gain', type=float, default=1.)
    parser.add_argument('--motion', action='store_true', help='save executed pose and movement for offline scoring')
    args = parser.parse_args()
    if not args.save.isidentifier():
        parser.error('expected a filename stem')
    if not 0 < args.gain <= 1:
        parser.error('expected camera gain in (0,1]')
    root = Path('/media')
    results = []
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        with Renderer(TEAM_BUILD/'libeval.so', ASSET, 'de_dust2', 24, backend='optix') as renderer:
            env = environment(renderer, 24, ffa=True, seats=12, solo=True, level='normal')
            policy = Policy(args.checkpoint, env.rgb)
            for profile in args.profiles:
                for seed in args.seeds:
                    name = root/f'{args.save}-{profile}.png' if seed==args.seeds[0] else None
                    motion = root/f'{args.save}-{profile}-{seed}.npz' if args.motion else None
                    row = trial(env,policy,seed,profile,args.seconds,name,fixed_delay=args.fixed_delay,
                                gain=args.gain,motion=motion)
                    print({k:v for k,v in row.items() if not isinstance(v,list)})
                    results.append(row)
    with (root/f'{args.save}.json').open('x') as out:
        json.dump(dict(checkpoint=args.checkpoint,results=results),out)
