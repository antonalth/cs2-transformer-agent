"""Fit a structured teacher to bounded traces collected from the simulator's built-in policy."""
import argparse
from pathlib import Path
import time

import torch

from .benchmark import report
from .fast import capture
from .mixed import Mixed
from .plan import pack
from .policy import bins, labels
from .teacher import Teacher


def train(args):
    torch.manual_seed(args.seed)
    model = Teacher("scene", args.chunk, args.players)
    if args.init:
        data = torch.load(args.init, weights_only=True, map_location="cpu")
        if data["mode"] != "scene" or data.get("chunk", False):
            raise ValueError("expected a scene planner for initialization")
        if args.chunk:
            weights = {k:v for k,v in data["policy"].items() if not k.startswith("planner.")}
            missing, extra = model.load_state_dict(weights, strict=False)
            if extra or any(not k.startswith(("chunk.", "players.")) for k in missing):
                raise ValueError("trunk mismatch")
        else:
            model.load_state_dict(data["policy"])
    model.cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=True, capturable=True)
    traces = [torch.load(path, weights_only=True, map_location="cpu") for path in args.traces]
    seeds = [s for t in traces for s in range(t["seed"], t["seed"]+t["batches"])]
    if len(set(seeds)) != len(seeds) or any(t["mode"] not in (0,1) for t in traces):
        raise ValueError("expected disjoint duel or skirmish traces")
    state, action = (torch.cat([t[key] for t in traces])[:args.limit].cuda() for key in ("states", "actions"))
    mouse = action[..., :2]
    targets = torch.cat((bins(mouse), action[..., 2:11].long()), -1)
    live = action[..., 11].bool()
    if (live.flatten(1).int().diff(dim=1)>0).any() or not live[:,0,0].all():
        raise ValueError("validity must be a nonempty prefix")
    meta = dict(mode="scene", chunk=args.chunk, init=args.init.stem if args.init else None,
                steps=args.steps, seed=args.seed, episodes=len(state), ticks=live.sum().item(), lr=args.lr,
                varied=all(t.get("vary", False) for t in traces), demos=bool(args.demos),
                players=args.players, modes=sorted({t["mode"] for t in traces}))
    index = torch.empty(64, device="cuda", dtype=torch.long)
    if args.demos:
        snapshot, video, native = args.demos
        pool = Mixed(snapshot, video, 32, 4, args.seed, 0, 1, native)
        ds = torch.empty_like(state[:32])
        dm = torch.empty_like(mouse[:32])
        dk = torch.empty((*dm.shape[:-1],11), dtype=torch.bool, device="cuda")
        if ds.size(1)>64 or len(ds)<32:
            raise ValueError("expected at least 32 traces of <=64 frames")
        meta["dataset"] = pool.identity

    def update():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if args.demos:
                # Balance objectives per source so short simulated episodes still contribute.
                h = model.observe(torch.cat((state[index[:32]], ds)))
                sim = model.chunk.loss(h[:32], mouse[index[:32]], targets[index[:32]], live[index[:32]])
                demo = model.chunk.loss(h[32:], dm, pack(labels(dm,dk)), torch.ones_like(dk[...,0]))
                loss = (sim+demo)*.5
            else:
                h = model.observe(state[index])
                if args.chunk:
                    loss = model.chunk.loss(h, mouse[index], targets[index], live[index])
                else:
                    mask = torch.rand((*h.shape[:2], 1), device=h.device) < .5
                    loss = model.planner.loss(h, targets[index], mask=mask, live=live[index]).sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        return loss.detach()

    stats = torch.empty(args.steps, device="cuda")
    for step in range(args.steps):
        index.random_(len(state))
        if args.demos:
            s, _, m, k = pool.get(step, state_only=True)
            offset = step % (65-ds.size(1))
            for dest, src in ((ds,s), (dm,m), (dk,k)):
                dest.copy_(src[:,offset:offset+ds.size(1)], non_blocking=True)
        if step == 12:
            graph = capture(update)
            torch.cuda.synchronize()
            start = time.perf_counter()
        stats[step].copy_(update() if step<12 else graph())
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    if not stats.isfinite().all() or opt.state[next(model.parameters())]["step"].item()!=args.steps:
        raise RuntimeError("invalid updates")
    report(stage="adapt", **meta, seconds=elapsed, first=stats[:20].mean().item(), last=stats[-20:].mean().item())
    with args.save.open("xb") as f:
        torch.save(dict(**meta, policy=model.state_dict(), trace_seeds=seeds), f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("save", type=Path)
    p.add_argument("traces", type=Path, nargs="+")
    p.add_argument("--init", type=Path)
    p.add_argument("--chunk", action="store_true")
    p.add_argument("--players", action="store_true")
    p.add_argument("--seed", type=int, default=6)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--lr", type=float, default=.0003)
    p.add_argument("--limit", type=int)
    p.add_argument("--demos", nargs=3, type=Path, metavar=("SNAPSHOT","VIDEO","NATIVE"))
    args = p.parse_args()
    if (args.demos or args.players) and not args.chunk:
        p.error("--demos and --players require --chunk")
    if args.steps<=12 or args.save.exists() or (args.limit is not None and args.limit<1):
        p.error("expected a fresh save path, positive limit and >12 steps")
    with torch.cuda.stream(torch.cuda.Stream()):
        train(args)
