"""Measure full causal training and saturated streaming at matched frame counts."""
import argparse
from dataclasses import replace
from pathlib import Path
import time

import torch

from .benchmark import report
from .fast import capture
from .motion import Motion
from .render import Renderer
from .student_data import encoder, windows
from .student_eval import Actor
from .student_train import load


def timed(fn, n):
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter()-start)/n


def measure(path, seconds, features, flow, actions, vision, rgb, packed, online=None, display=False):
    model = load(path).train()
    length = seconds*16
    model.c = replace(model.c, context=length)
    count = len(flow)
    data = dict(patches=features.view(-1, length, 300, 384), flow=flow.view(-1, length, 440).clone(),
                actions=actions.view(-1, length, 4, 11),
                live=torch.ones(count//length, length, 4, device='cuda', dtype=torch.bool))
    data['flow'][:, 0].zero_()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, fused=True, capturable=True)

    def update():
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            loss = model.losses(data).sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        return loss.detach()

    torch.cuda.reset_peak_memory_stats()
    for _ in range(5):
        update()
    graph = capture(update)
    sec = timed(graph, 16)
    if not graph().isfinite():
        raise ValueError('nonfinite loss')
    report(stage='horizon_train', model=path.stem, seconds=seconds, frames=count,
           batch=count//length, fps=count/sec, peak_gb=torch.cuda.max_memory_allocated()/1e9)
    if online is not None:
        def replay():
            patches, motion, _ = online()
            features.copy_(patches)
            data['flow'].flatten(0, 1).copy_(motion)
            data['flow'][:, 0].zero_()
            return graph()
        if not replay().isfinite():
            raise ValueError('invalid online step')
        sec = timed(replay, 12)
        report(stage='online', model=path.stem, seconds=seconds, display=display, fps=count/sec)
        return
    del graph, opt
    model.eval()
    for block in model.blocks:
        block.packed_decode = packed
    with torch.inference_mode():
        for lanes in [1, 32]:
            actor = Actor(model, vision, rgb[:lanes].contiguous())
            actor.cache[1].fill_(length)
            for _ in range(4):
                actor.decide()
            sec = timed(actor.decide, 160 if lanes == 1 else 48)
            report(stage='horizon_live', model=path.stem, seconds=seconds, lanes=lanes, packed=packed,
                   ms=sec*1000, fps=lanes/sec, kv_mib_lane=actor.cache[0].nbytes/lanes/2**20)
            del actor


@torch.inference_mode()
def history_test(args):
    """Keep local RGB and motion fixed. Reset temporal attention at different intervals."""
    from .teacher_score import score_prediction
    states, actions = windows(args.work, 16, 'dev')
    net = load(args.work/f'student/{args.name}.pt')
    vision = encoder(args.vision, net.backbone)
    motion = Motion('cuda', grid=True)
    predictions = {s: [] for s in args.seconds}
    with Renderer(args.work/'build/libm6render.so', args.asset, 'de_dust2', 64, backend='optix') as render:
        for clip in states.split(960):
            rgb = torch.cat([render(s) for s in clip.split(64)])
            patches = torch.cat([vision(x).bfloat16() for x in rgb.split(64)])
            flow = motion.clip(rgb)
            for sec, rows in predictions.items():
                length = sec*16
                if 960 % length:
                    raise ValueError('reset interval must divide one minute')
                net.c = replace(net.c, context=length)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    pred = net(patches.view(-1, length, 300, 384), flow.view(-1, length, 440))
                rows.append(pred.reshape(960, 4, 11))
    # Score the last 30 seconds. score_prediction skips four startup frames.
    y = actions.view(-1, 960, 4, 11)[:, 476:]
    for sec, rows in predictions.items():
        score_prediction(torch.stack(rows)[:, 476:], y[..., :2], y.long(), source='minute_render',
                         model=args.name, reset_seconds=sec, clips=len(y))


def run(args):
    if args.history_test:
        return history_test(args)
    states, actions = windows(args.work)
    vision = encoder(args.vision)
    motion = Motion('cuda', grid=True)
    if args.display:
        from .fidelity import overlay
        hud = overlay()
    with Renderer(args.work/'build/libm6render.so', args.asset, 'de_dust2', 64, backend='optix') as render:
        @torch.no_grad()
        def process():
            pixels = torch.cat([hud(render(s), s) if args.display else render(s) for s in states.split(64)])
            features = torch.cat([vision(x).bfloat16() for x in pixels.split(64)])
            flow = torch.cat([motion.clip(x) for x in pixels.split(960)])
            return features, flow, pixels
        features, flow, pixels = process()
        report(stage='preprocess', model=args.name, frames=len(states), display=args.display,
               fps=len(states)/timed(process, 5))
        for sec in args.seconds:
            measure(args.work/f'student/{args.name}.pt', sec, features, flow, actions,
                    vision, pixels, args.packed, process if args.online else None, args.display)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('work', 'vision', 'asset'):
        p.add_argument(key, type=Path)
    p.add_argument('name')
    p.add_argument('--packed', action='store_true')
    p.add_argument('--online', action='store_true')
    p.add_argument('--display', action='store_true')
    p.add_argument('--history-test', action='store_true')
    p.add_argument('--seconds', nargs='+', type=int, choices=[1, 4, 30, 40, 60])
    args = p.parse_args()
    if not args.seconds:
        args.seconds = [1, 4, 30, 60] if args.history_test else [1, 4, 30, 40, 60]
    if args.history_test and 40 in args.seconds:
        p.error('supply --seconds 1 4 30 60 for equal-size resets')
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)
