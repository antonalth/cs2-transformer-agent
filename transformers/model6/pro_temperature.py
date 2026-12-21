"""Replay a saved PPO policy with different movement temperatures, outside DDP."""
import argparse
from functools import partial
from itertools import product
import gc
import json
import math
import os
import time

import numpy as np
import torch

from . import pro_ppo as p
from .pro_monitor import match
from .pro_sampling import MovementSampler, SAMPLERS


@torch.no_grad()
def run(args):
    root = p.ROOT / args.name / p.ARM / 'ppo'
    base = root / 'benchmarks' / f'step{args.step}'
    state = torch.load(root / f'step{args.step}.pt', map_location='cpu', mmap=True, weights_only=True)
    if (state['step'] != args.step or state['config']['tag'] != p.ARM
            or state['counts'] != json.loads((base / 'summary.json').read_text())['counts']):
        raise ValueError('checkpoint does not match the benchmark')
    net = p.build(p.ARM, state['config']['identity']['seed'])
    net.load_state_dict(state['net'], strict=True)
    net.cuda().eval()
    del state
    bank = p.feed.load_scenes()
    hud = p.feed.TeamHUD('cuda')
    vision = p.feed.encoder(p.feed.VISION)
    arms = list(product(args.samplers,args.temps))
    if args.confirm:
        arms = list(dict.fromkeys([('independent',.35),('independent',1.),*arms]))
    with p.feed.Renderer(p.feed.TEAM_BUILD/'libeval.so', p.feed.ASSET, 'de_dust2', 30, backend='optix') as r:
        for sampler,temp in arms:
            folder = root / 'movement' / f'step{args.step}'
            if args.confirm:
                folder = folder / 'confirm'
            if sampler != 'independent':
                folder = folder / sampler
            folder = folder / f't{temp:g}'
            folder.mkdir(exist_ok=True, parents=True)
            for mode in args.modes:
                file = f'{mode}-{args.rank}.npz'
                if (folder/file).exists():
                    continue
                start = time.monotonic()
                draw = MovementSampler(sampler, p.EVAL)
                stats = match(r, bank, vision, hud, net, args.rank, mode, False, folder,
                              partial(p.collect, movement_temp=temp, movement_sampler=draw),
                              local=True, confirm=args.confirm)
                reference = root/'movement'/f'step{args.step}'/'confirm'/'t0.35' if args.confirm else base
                with np.load(folder/file) as a, np.load(reference/file) as b:
                    for field in ('initial', 'seed'):
                        np.testing.assert_array_equal(a[field], b[field])
                    control = not args.confirm and temp == .35 and sampler == 'independent'
                    identical = np.array_equal(a['trace'], b['trace']) if control else None
                print(json.dumps(dict(rank=args.rank, sampler=sampler, temp=temp, mode=mode, **stats,
                      identical=identical, seconds=round(time.monotonic()-start, 1),
                      gb=round(torch.cuda.max_memory_reserved()/1e9, 2))), flush=True)
                gc.collect()
                torch.cuda.empty_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('step', type=int)
    parser.add_argument('rank', type=int, choices=range(4))
    parser.add_argument('--temps', type=float, nargs='+', default=[.35,.7,.5,1.,.2])
    parser.add_argument('--samplers', nargs='+', choices=SAMPLERS, default=['independent'])
    parser.add_argument('--confirm', action='store_true',
                        help='64 fresh FFA starts, including independent 0.35 and 1.00 controls')
    parser.add_argument('--modes', nargs='+', choices=['tdm','ffa'], default=['tdm','ffa'])
    args = parser.parse_args()
    if args.confirm and args.modes != ['ffa']:
        parser.error('confirmation requires --modes ffa')
    if (not args.name.isidentifier() or not all(math.isfinite(t) and t>0 for t in args.temps)
            or os.getenv('M7_SOUND')!='balanced' or os.getenv('M7_HRTF')!='steam'
            or os.getenv('M6_REPLAY')!='scoped-v5'):
        parser.error('use the production render and stereo settings, valid name and positive temperatures')
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(.15)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)
