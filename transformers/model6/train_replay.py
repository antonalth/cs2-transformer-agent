"""Short, fixed-shape CUDA cloning runs from cached scenes, including optional DDP."""
import argparse
import hashlib
from contextlib import nullcontext
from dataclasses import asdict
import tempfile
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from .bc import replay_batches
from .benchmark import report
from .fast import Vision, capture, step
from .mixed import Mixed
from .mouse import HEADS
from .motion import Motion
from .policy import Config, Policy, labels, previous_actions
from .plan import PlanPolicy, pack
from .teacher import Teacher
from .render import BACKENDS, Renderer


def train(args, rank, world):
    from transformers import AutoModel

    torch.manual_seed(args.seed)
    b, t = args.batch, 64
    source = AutoModel.from_pretrained(args.vision, local_files_only=True).cuda().eval().requires_grad_(False)
    if args.stock:
        encode = Vision(source)
    else:
        from .vision import FrozenSmall
        encode = FrozenSmall(source)
    cls = PlanPolicy if args.ticks64 else Policy
    policy = cls(Config(history=args.history, mouse_head=args.mouse_head, motion=args.motion,
                        regions=args.regions, grid=args.grid)).cuda()
    model = (DistributedDataParallel(policy, device_ids=[rank], static_graph=True, gradient_as_bucket_view=True)
             if world > 1 else policy)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=True, capturable=True)
    pool = None
    start_step = 0
    if args.snapshot:
        pool = Mixed(args.snapshot, args.video, b, args.real, args.seed, rank, world, args.ticks64)
    else:
        batches = replay_batches(args.work / "scenes", args.work, args.map, b*world, t,
                                 np.random.default_rng(args.seed))
    run = dict(world=world, batch=b, real=args.real, seed=args.seed, backend=args.backend,
               lr=args.lr, history_dropout=args.history_dropout, config=asdict(policy.c),
               dataset=pool.identity if pool else None)
    if args.mouse_zero_weight != 1.:
        run["mouse_zero_weight"] = args.mouse_zero_weight
    if args.ticks64:
        run["plan_ticks"] = 16
        if args.plan_mask:
            run["plan_mask"] = args.plan_mask
    teacher = None
    if args.teacher:
        weights = torch.load(args.teacher, map_location="cpu", weights_only=True)
        if weights.get("chunk"):
            raise ValueError("soft logit distillation requires an autoregressive planner teacher")
        if weights["dataset"] != pool.identity:
            raise ValueError("teacher and student must use the same training split")
        teacher = Teacher(weights["mode"]).cuda().eval().requires_grad_(False)
        teacher.load_state_dict(weights["policy"])
        del weights
        teacher_input = torch.empty((b, t, 108), device="cuda")
        run["teacher_sha256"] = hashlib.sha256(args.teacher.read_bytes()).hexdigest()
    if args.resume:
        checkpoint = torch.load(args.resume, weights_only=True, map_location="cpu")
        checkpoint["run"]["config"].setdefault("mouse_head", "flat")
        checkpoint["run"]["config"].setdefault("motion", False)
        checkpoint["run"]["config"].setdefault("regions", False)
        checkpoint["run"]["config"].setdefault("grid", False)
        if run != checkpoint["run"]:
            raise ValueError("resume requires the same dataset, policy and batch settings")
        policy.load_state_dict(checkpoint["policy"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = checkpoint["steps"]
        del checkpoint
    history_mask = torch.empty((b, t, 1), dtype=torch.bool, device="cuda")
    rgb = torch.empty((t, 240, 320, 3), dtype=torch.uint8, device="cuda")
    features = torch.empty((b, t, 300, 384), device="cuda")
    audio = torch.zeros((b, t, 2, 1500), device="cuda")
    present = torch.zeros((b, t), dtype=torch.bool, device="cuda")
    slots = 4 if args.ticks64 else 2
    mouse = torch.empty((b, t, slots, 2), device="cuda")
    keys = torch.empty((b, t, slots, 11), device="cuda", dtype=torch.bool)
    flow = Motion("cuda", grid=args.grid) if args.motion else None
    motion = torch.empty((b, t, policy.c.motion_dim), device="cuda") if flow else None

    def vision():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return (encode(rgb), flow.clip(rgb)) if flow else encode(rgb)

    def store(i, encoded):
        if flow:
            encoded, cue = encoded
            motion[i].copy_(cue)
        features[i].copy_(encoded)

    def update():
        targets = labels(mouse, keys)
        previous = previous_actions(targets).masked_fill(history_mask, 0) if args.history else None
        if args.plan_mask:
            previous = history_mask
        soft = None
        if teacher is not None:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                summary = teacher.observe(teacher_input)
                soft = teacher.planner.training_logits(summary, pack(targets), previous)[0]
        return step(model, optimizer, features, audio, present, targets, previous,
                    args.mouse_zero_weight, motion, bool(args.ticks64), soft)

    renderer = (Renderer(args.work / "build/libm6render.so", args.asset, args.map, t, backend=args.backend)
                if args.real < b else nullcontext())
    with renderer as render:
        def iteration(encoder, learn, index):
            if pool:
                states, videos, moves, buttons = pool.get(index, include_video_states=teacher is not None)
                if teacher is not None:
                    teacher_input.copy_(states, non_blocking=True)
                    states = states[:b-args.real]
            else:
                items, _ = next(batches)
                states, _, _, moves, buttons = [x[rank*b:(rank+1)*b] for x in items]
                videos = None
            if args.history or args.plan_mask:
                rng = np.random.default_rng([args.seed, index, rank])
                mask = rng.random((b, t, 1)) < (args.plan_mask or args.history_dropout)
                history_mask.copy_(torch.from_numpy(mask), non_blocking=True)
            mouse.copy_(moves, non_blocking=True)
            keys.copy_(buttons, non_blocking=True)
            if states is not None:
                for i, batch in enumerate(states.cuda(non_blocking=True)):
                    rgb.copy_(render(batch))
                    store(i, encoder())
            if videos is not None:
                for i, video in enumerate(videos, start=b-args.real):
                    rgb.copy_(video, non_blocking=True)
                    store(i, encoder())
            return learn()

        for i in range(args.warmup):
            stats = iteration(vision, update, start_step+i)
        if not torch.isfinite(stats).all():
            raise RuntimeError("nonfinite warmup")
        encoder = vision if args.eager else capture(vision)
        if not args.eager:
            torch.testing.assert_close(encoder(), vision(), atol=0, rtol=0)
        learn = update if args.eager else capture(update)
        rows = torch.empty((args.steps, 6), device="cuda")
        torch.cuda.synchronize()
        if world > 1:
            dist.barrier()
        start = time.perf_counter()
        for i in range(args.steps):
            rows[i].copy_(iteration(encoder, learn, start_step+args.warmup+i))
        torch.cuda.synchronize()
        elapsed = torch.tensor(time.perf_counter()-start, device="cuda")
        if world > 1:
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            dist.all_reduce(rows, op=dist.ReduceOp.AVG)
            # Changing data on each rank must still produce the same policy.
            weights = torch.nn.utils.parameters_to_vector(policy.parameters()).detach()
            reference = weights.clone()
            dist.broadcast(reference, src=0)
            error = (reference - weights).abs().max()
            dist.all_reduce(error, op=dist.ReduceOp.MAX)
            if error.item() != 0:
                raise RuntimeError(f"DDP policy weights diverged by {error.item()}")
        if not torch.isfinite(rows).all():
            raise RuntimeError("nonfinite cloning statistics")
        completed = start_step + args.warmup + args.steps
        assert optimizer.state[next(model.parameters())]["step"].item() == completed
        if rank == 0:
            loss = rows[:, :-1].sum(-1)
            report(stage="replay_bc", real=args.real, history=args.history, completed=completed,
                   plan_ticks=run.get("plan_ticks", 0),
                   plan_mask=args.plan_mask, regions=args.regions, grid=args.grid,
                   teacher=teacher.mode if teacher else None,
                   parameters=sum(p.numel() for p in policy.parameters()), backend=args.backend,
                   mouse_head=args.mouse_head, motion=args.motion, mouse_zero_weight=args.mouse_zero_weight,
                   world=world, stock=args.stock,
                   graph=not args.eager, frames=b*t*world, steps=args.steps, warmup=args.warmup,
                   fps=b*t*world*args.steps/elapsed.item(), seconds=elapsed.item(),
                   first=loss[0].item(), last=loss[-1].item(), mean=loss.mean().item(),
                   max_grad_norm=rows[:, -1].max().item())
            if args.save:
                payload = dict(policy=policy.state_dict(), steps=completed, run=run,
                               options={k: str(v) for k, v in vars(args).items()})
                if pool:
                    payload["optimizer"] = optimizer.state_dict()
                with tempfile.NamedTemporaryFile(dir=args.save.parent) as f:
                    torch.save(payload, f)
                    f.flush()
                    args.save.hardlink_to(f.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("vision", type=Path)
    p.add_argument("asset", type=Path)
    p.add_argument("--map", default="de_dust2")
    p.add_argument("--backend", choices=BACKENDS, default="optix")
    p.add_argument("--stock", action="store_true")
    p.add_argument("--eager", action="store_true")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--warmup", type=int, default=12)
    p.add_argument("--seed", type=int, default=6)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--save", type=Path)
    p.add_argument("--snapshot", type=Path)
    p.add_argument("--ticks64", type=Path, help="native controls directory for 16-tick plans")
    p.add_argument("--plan-mask", type=float, default=0., help="replace whole previous-action sequences with idle")
    p.add_argument("--video", type=Path)
    p.add_argument("--real", type=int, default=0, help="recorded sequences per rank per update")
    p.add_argument("--history", action="store_true")
    p.add_argument("--mouse-head", choices=HEADS, default="flat")
    p.add_argument("--motion", action="store_true", help="use past-to-current RGB displacement at the output")
    p.add_argument("--regions", action="store_true", help="query 12 ViT regions after temporal attention")
    p.add_argument("--grid", action="store_true", help="include local motion from 54 overlapping crops")
    p.add_argument("--teacher", type=Path, help="distill a structured teacher with 50% soft targets")
    p.add_argument("--history-dropout", type=float, default=.5)
    p.add_argument("--mouse-zero-weight", type=float, default=1.,
                   help="relative CE weight for each axis's central mouse bin")
    p.add_argument("--resume", type=Path)
    args = p.parse_args()
    if args.grid and not args.motion:
        p.error("--grid requires --motion")
    if args.teacher and not args.ticks64:
        p.error("--teacher requires --ticks64")
    if not 0 <= args.plan_mask <= 1 or args.plan_mask and not args.ticks64:
        p.error("--plan-mask requires --ticks64 and a probability in [0,1]")
    if args.ticks64 and (not args.snapshot or args.history or args.mouse_head != "flat" or args.mouse_zero_weight != 1.):
        p.error("16-tick plans require a snapshot and default action settings")
    if args.save and args.save.exists():
        p.error("choose a new checkpoint path")
    if not 0 < args.mouse_zero_weight <= 1:
        p.error("expected a mouse zero weight in (0,1]")
    if not 0 <= args.real <= args.batch or not 0 <= args.history_dropout <= 1:
        p.error("invalid real sequence count or history dropout")
    if (args.resume or args.real) and not args.snapshot or args.real and not args.video:
        p.error("resume and mixed BC require a snapshot, mixed BC also requires --video")
    if args.snapshot and args.map != "de_dust2":
        p.error("the snapshot loader currently supports Dust II")
    rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if args.steps < 1 or args.batch < 1 or args.warmup < (12 if world > 1 else 3):
        p.error("invalid batch, step count or insufficient graph warmup")
    torch.cuda.set_device(rank)
    if world > 1:
        dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    try:
        with torch.cuda.stream(torch.cuda.Stream()):
            train(args, rank, world)
    finally:
        if world > 1:
            dist.destroy_process_group()
