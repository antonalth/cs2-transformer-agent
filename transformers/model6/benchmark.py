"""Measure resident GPU workloads, with synchronized wall times and CUDA event latencies."""
import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch

from .fast import Vision, Stream, capture, step
from .policy import Config, Policy, greedy, labels
from .mouse import HEADS, DECODERS


def report(**data):
    print(json.dumps(data), flush=True)


def timed(name, fn, frames, n, warm=5, **tags):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(n+1)]
    for e in events:
        e.record()
    torch.cuda.synchronize()
    start = time.perf_counter()
    events[0].record()
    for i in range(n):
        result = fn()
        events[i+1].record()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    ms = [a.elapsed_time(b) for a, b in zip(events, events[1:])]
    report(stage=name, frames=frames, n=n, fps=round(n*frames/elapsed, 1),
           p50_ms=round(float(np.median(ms)), 4), p99_ms=round(float(np.percentile(ms, 99)), 4),
           peak_MiB=round(torch.cuda.max_memory_allocated()/2**20), **tags)
    return result


@torch.inference_mode()
def live(encoder, model, b, decoder):
    # Check resets and cache wrap with changing inputs before timing controls.
    ref = Stream(model, encoder, b, sample=False)
    fast = Stream(model, encoder, b, sample=False)
    replay = fast.compile()
    errors = []
    for i in range(72):
        ref.rgb.random_(256)
        ref.audio.normal_()
        ref.reset[0] = i == 22
        fast.rgb.copy_(ref.rgb)
        fast.audio.copy_(ref.audio)
        fast.reset.copy_(ref.reset)
        expected, actual = ref.eager(), replay()
        errors.extend((x-y).abs().max() for x, y in zip(expected, actual))
        if model.c.history:
            ref.feedback(greedy(expected))
            fast.feedback(greedy(actual))
    error = torch.stack(errors).max().item()
    report(stage="cache-parity", batch=b, max_abs=error)
    assert error < .005
    fast.sample = decoder is None
    fast.decoder = decoder
    run = fast.compile()
    if fast.sample:
        _, lp = run()
        prev = lp.clone()
        _, current = run()
        assert not torch.equal(prev, current) and torch.isfinite(current).all()
    else:
        ref.cache[1].zero_()
        ref.decoder = decoder
        for expected, actual in zip(ref.eager(), run(), strict=True):
            torch.testing.assert_close(expected, actual)
    for mode, request in (("eager", fast.eager), ("graph", run)):
        def call():
            result = request()
            fast.feedback(result[0] if fast.sample else result)
            return result
        timed("live", call, b, 300, mode=mode, decoder=decoder)
        # One request at a time, including Python overhead and synchronization.
        samples = []
        for _ in range(250):
            t = time.perf_counter()
            call()
            torch.cuda.current_stream().synchronize()
            samples.append((time.perf_counter()-t)*1e3)
        report(stage="live_sync", mode=mode, batch=b, decoder=decoder, n=len(samples),
               p50_ms=float(np.median(samples)), p99_ms=float(np.percentile(samples, 99)))


def train(model, encoder, b):
    t = 64
    rgb = torch.randint(0, 256, (b*t, 240, 320, 3), device="cuda", dtype=torch.uint8)
    audio = torch.randn(b, t, 2, 1500, device="cuda")
    present = torch.ones((b, t), device="cuda", dtype=torch.bool)
    target = labels(torch.randn(b, t, 2, 2, device="cuda"), torch.rand(b, t, 2, 11, device="cuda") < .1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, fused=True, capturable=True)

    def vision():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return encoder(rgb).unflatten(0, (b, t))

    features = vision()
    for what in ("cached", "rgb"):
        def update():
            return step(model, optimizer, features if what == "cached" else vision(), audio, present, target)
        for mode in ("eager", "graph"):
            fn = update if mode == "eager" else capture(update)
            stats = timed(what, fn, b*t, 35, mode=mode)
            assert torch.isfinite(stats).all()


def main():
    from transformers import AutoModel
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vision", type=Path)
    parser.add_argument("--stage", choices=("all", "live", "train", "vision"), default="all")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--history", action="store_true", help="feed sampled controls back in the live test")
    parser.add_argument("--mouse-head", choices=HEADS, default="flat")
    parser.add_argument("--motion", action="store_true")
    parser.add_argument("--decoder", choices=DECODERS, help="deterministic live controls instead of sampling")
    args = parser.parse_args()
    if (args.history or args.motion or args.decoder) and args.stage != "live":
        parser.error("--history, --motion and --decoder require --stage live")
    torch.manual_seed(6)
    report(stage="device", name=torch.cuda.get_device_name(), torch=torch.__version__, seed=6,
           fast=args.fast, history=args.history, motion=args.motion, mouse_head=args.mouse_head)
    with torch.cuda.stream(torch.cuda.Stream()):
        model = Policy(Config(history=args.history, mouse_head=args.mouse_head, motion=args.motion)).cuda()
        source = AutoModel.from_pretrained(args.vision, local_files_only=True).cuda().eval().requires_grad_(False)
        if args.fast:
            from .vision import FrozenSmall
        encoder = FrozenSmall(source) if args.fast else Vision(source)
        if args.stage in ("live", "all"):
            model.eval()
            for b in (1, 5):
                live(encoder, model, b, args.decoder)
        if args.stage in ("vision", "all"):
            for w, h in ((224, 160), (320, 240), (640, 480)):
                current = FrozenSmall(source, w, h) if args.fast else encoder
                for n in (1, 32, 64, 128, 256):
                    rgb = torch.randint(0, 256, (n, h, w, 3), device="cuda", dtype=torch.uint8)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        def fn():
                            return current(rgb)
                        if args.fast:
                            torch.testing.assert_close(fn(), Vision(source)(rgb), rtol=0, atol=0)
                        out = timed("vision", fn, n, 30, width=w, mode="eager")
                        assert out.shape[1] == (w//16)*(h//16)
                        graph = capture(fn)
                        check = timed("vision", graph, n, 30, width=w, mode="graph")
                        torch.testing.assert_close(out, check)
                        del out, check, graph
        if args.stage in ("train", "all"):
            model.train()
            for b in (1, 4, 8):
                train(model, encoder, b)
                gc.collect()
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
