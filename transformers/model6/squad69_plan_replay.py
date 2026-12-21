"""Recover a G200 match's actual plans from the full-rate, pre-inference RGB log.

Replay the original causal inference path and verify every sampled action before
export. Pose and combat telemetry are only used by the subsequent scorer.
"""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from . import squad66
from .dm_joint import RecordedDraw
from .dm_steering import Steering, SteeredDecoder
from .rl_single_cache import decoder
from .single import CHANNELS
from .squad69_eval import Camera
from .squad69_planner_probe import model
from .squad69_shuffle import select_device
from .squad69_stream import SEED, VISION, encoder


@torch.no_grad()
def replay(root, recording, out, block):
    with np.load(recording / f'data{block}.npz') as raw:
        trace, expected = raw['trace'], raw['actions']
        assert raw['exact'].all()
    with np.load(root / 'matches' / f'bc010_dm_{block}.npz') as baseline:
        np.testing.assert_array_equal(trace, baseline['trace'])
    frames = np.load(recording / f'rgb{block}.npy', mmap_mode='r')
    w, seats, steps, _ = trace.shape
    n = seats * w
    assert (w, seats, steps) == (6, 5, 960) and frames.shape == (steps, n, 240, 320, 3)
    net, step = model(root / 'bc010.pt')
    assert step == 4767
    select_device(4200)  # No OptiX, renderer, or simulator state on this path.
    torch.manual_seed(SEED)
    squad66.MAX_GROUPS = steps // squad66.STRIDE
    with torch.cuda.stream(torch.cuda.Stream()):
        rgb = torch.zeros((n, 240, 320, 3), device='cuda', dtype=torch.uint8)
        eye = Camera(SimpleNamespace(n=n, rgb=rgb), net.cuda(), encoder(VISION))
        eye.begin()
        ctl = net.stream(net, w)
        draw = RecordedDraw(decoder(eye.cfg))
        decode = SteeredDecoder(Steering(), draw, rgb, eye.cfg.threshold)
        rng = torch.Generator(device='cuda').manual_seed(696000 + 10*block + 50001)
        live, fresh = [torch.as_tensor(trace[..., j] > 0, device='cuda').reshape(n, steps)
                       for j in (12, 17)]
        preds, actions, feats = [], [], []
        buf = torch.empty_like(rgb, device='cpu')
        for t, frame in enumerate(frames):
            np.copyto(buf.numpy(), frame)
            rgb.copy_(buf)
            eye.reset.copy_(fresh[:, t])
            h, x = eye.controls()
            features = torch.cat((h, x.bfloat16()), -1)
            p, _ = ctl(features, live[:, t], eye.reset)
            actions.append(decode(p.split(CHANNELS, -1), rng, eye.reset, eye.confidence))
            feats.append(features)
            if t % squad66.STRIDE == 0:
                preds.append(ctl.z)
            if (t+1) % 240 == 0:
                print('replayed frames', t+1, 'reserved MiB', torch.cuda.memory_reserved() // 2**20)
        actual = torch.stack(actions).cpu().numpy()
        print('exact player decisions', (actual == expected).all((2, 3)).sum(), '/', steps*n)
        np.testing.assert_array_equal(actual, expected)
        plan = torch.stack(preds, 1).view(w, seats, -1, net.plan_width).cpu().numpy()
        assert np.isfinite(plan).all()
        np.savez_compressed(out / f'bc010_plans_{block}.npz', plan=plan, trace=trace,
                            exact_decisions=n*steps, step=step)
        # A small optional cache lets the executor be probed on the same images.
        torch.save(torch.stack(feats, 1).cpu(), out / f'bc010_features_{block}.pt')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('recording', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--block', type=int, default=2)
    args = parser.parse_args()
    replay(args.root, args.recording, args.out, args.block)
