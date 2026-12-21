"""Matched throughput with real 7B_static_sim weights. No checkpoints are written."""

import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch

from .rl_squad7 import build, load, loss7, optimizer
from .squad65_play import play
from .squad69_eval import Camera
from .squad69_stream import (
    ASSET,
    TEAM_BUILD,
    Renderer,
    TeamWorlds,
    TeamHUD,
    VISION,
    encoder,
    load_scenes,
    manifest,
    stream,
    Online,
    Frozen,
    NATIVE,
)
from .sound_live import ListeningCamera

ROOT = Path("/out/squad7/static01")


def model(stereo):
    name = "B_static_sim"
    ck = load(ROOT / name / "step4096.pt")
    net = build(name, load(ROOT / "resume.pt")["net"])
    net.load_state_dict(ck["net"])
    if stereo:
        net.enable_stereo()
    return net.cuda()


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.no_grad()
def dm(stereo, args):
    net = model(stereo).eval()
    net.max_groups = 120
    vision = encoder(VISION)
    hud = TeamHUD("cuda")
    with Renderer(TEAM_BUILD / "libeval.so", ASSET, "de_dust2", args.worlds * 5, backend="optix") as r:
        env = TeamWorlds(
            r, load_scenes(), args.worlds, dm=True, seats=5, spacing=800, reaction=12, inplace=True
        )
        eye = (ListeningCamera if stereo else Camera)(env, net, vision)
        try:
            if stereo and args.check_round:
                rd = TeamWorlds(r, load_scenes(), args.worlds, dm=False, seats=5, inplace=True)
                play(rd, eye, hud, net, "full", 696052, benchmark_steps=64)
                if not eye.distinct or (eye.ticks is not None and
                        (eye.env is not rd or not eye.device_ticks.any() or hasattr(env,'sound_kernel'))):
                    raise ValueError("no sound transition in round mode")
            play(env, eye, hud, net, "dm", 696050, benchmark_steps=48)
            if stereo and eye.ticks is not None and eye.env is not env:
                raise ValueError("sound kernel did not return to DM")
            elapsed, kills, active = [], [], []
            for rep in range(args.repeats):
                start = sync()
                trace, _, _, report = play(
                    env, eye, hud, net, "dm", 696000 + 10 * rep, benchmark_steps=args.frames
                )
                elapsed.append(sync() - start)
                kills.append(report["kills"])
                if stereo:
                    active.append(eye.distinct)
            if stereo and not all(active):
                raise ValueError("silent rollout")
            return dict(
                times=elapsed,
                kills=kills,
                nonzero=active,
                rate=args.worlds * 5 * args.frames * len(elapsed) / sum(elapsed),
            )
        finally:
            if stereo:
                eye.close()


def supervised(stereo, args):
    # Reuse identical streams and update schedules for both arms. One warm-up batch
    # precedes measurement, including initialization of optimizer state and demo parser.
    rows, roads, _ = manifest()
    sha = next(k for k in rows if k.startswith("013956f653"))
    clips = [c for c in rows[sha]["clips"] if c[-1] >= 650 and len(c[3]) == 5]
    if len(clips) < args.batches + 1:
        raise ValueError("not enough clips")
    plan = [("de_dust2", [(sha, c)]) for c in clips[: args.batches + 1]]
    net = model(stereo).train()
    opt = optimizer(net)
    for g in opt.param_groups:
        g["lr"] = g["peak"] * 0.1
    front = Frozen()
    count = 0
    elapsed = []
    with Renderer(TEAM_BUILD / "libeval.so", ASSET, "de_dust2", NATIVE * 5, backend="optix") as renderer:
        on = Online(front, roads, renderer)
        on.switch("de_dust2")
        try:
            for i, (h, b) in enumerate(
                stream(rows, plan, 0, 0, False, native_offset=17000, stereo=stereo)
            ):
                torch.cuda.manual_seed(7073 + i)
                human, native = on.human(h), on.bot(b)
                poses = on.native.select(on.native.scan()).transpose(0, 1).contiguous()
                opt.zero_grad(set_to_none=True)
                loss, stats = loss7(net, human, native, poses)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                if stereo and i == 0:
                    g = net.trunk.audio[-1].weight.grad.norm().item()
                    if not (
                        np.isfinite(g) and g > 0 and h[-1].abs().sum() > 0 and b[-1].abs().sum() > 0
                    ):
                        raise RuntimeError("missing stereo gradient or signal")
                    print("stereo projection gradient", g, flush=True)
                now = sync()
                if i:
                    count += plan[i][1][0][1][-1]
                    elapsed.append(now - last)
                last = now
                print(
                    "batch",
                    i,
                    round(loss.item(), 3),
                    round(elapsed[-1], 3) if elapsed else "warmup",
                    flush=True,
                )
                del loss, human, native
        finally:
            on.close()
    return dict(
        times=elapsed,
        human=count,
        bot=args.batches * NATIVE * 5,
        rate=count / sum(elapsed),
        peak_gb=torch.cuda.max_memory_allocated() / 1e9,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["dm", "bc"])
    parser.add_argument("--order", choices=["off-on", "on-off", "on", "off"], default="off-on")
    parser.add_argument("--worlds", type=int, default=6)
    parser.add_argument("--frames", type=int, default=320)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--batches", type=int, default=12)
    parser.add_argument("--check-round", action="store_true")
    parser.add_argument("--name", default="bench")
    args = parser.parse_args()
    from .sound_cues import mode, profile
    args.mix = mode()
    args.audio = profile()
    if not args.name.replace("-", "_").isidentifier() or not 1 <= args.frames <= 960:
        parser.error("invalid benchmark name or length")
    out = dict(settings=vars(args), device=torch.cuda.get_device_name())
    for arm in args.order.split("-"):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        out[arm] = (dm if args.mode == "dm" else supervised)(arm == "on", args)
        if "on" in out and "off" in out:
            out["loss_pct"] = 100 * (1 - out["on"]["rate"] / out["off"]["rate"])
        stats = json.dumps(out, indent=2, allow_nan=False)
        (Path("/reports") / (args.name + ".json")).write_text(stats)
        print(stats, flush=True)


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
