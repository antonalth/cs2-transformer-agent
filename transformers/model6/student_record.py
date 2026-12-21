"""Write the original observer frames and synchronized telemetry for one policy rollout."""
import json

import torch


def record(args, actor, env):
    lane = args.lane
    if not 0 <= lane < env.n or len(args.modes) != 1:
        raise ValueError('choose one mode and a valid lane')
    mode, = args.modes
    env.reset(args.seed, mode)
    actor.reset.fill_(True)
    frames, rows = [], []
    for _ in range(args.frames):
        frames.append(env.view()[lane].clone())
        state = env.observe()[lane].clone()
        action = actor.decide()[0]
        rows.append(torch.cat((state[[106, 7]], action[lane].flatten())))
        env.advance(action)
        if env.stats[lane, 5].item():
            break
    frames.append(env.view()[lane].clone())
    base = args.out/f'{args.name}-{args.seed}-{mode}-lane{lane}'
    torch.stack(frames).cpu().numpy().tofile(base.with_suffix('.rgb'))
    meta = dict(model=args.name, mode=mode, seed=args.seed, lane=lane, lanes=env.n,
                stats=env.stats[lane].tolist(), observations=len(rows))
    print(json.dumps(meta))
    meta['rows'] = torch.stack(rows).tolist()
    base.with_suffix('.json').write_text(json.dumps(meta))
