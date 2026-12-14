"""Offline-only structured-state controls for the pixel planner."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from .benchmark import report
from .fast import capture
from .mixed import Mixed
from .plan import Planner, pack
from .policy import Config, Block, labels

MODES = ("motion", "ego", "scene")


def state_features(states):
    """No ID, match time, action, future or cross-clip derivative in these inputs."""
    players = states[..., :90].unflatten(-1, (10, 9))
    slot = states[..., -1:].long()
    ego = players.gather(2, slot[..., None].expand(-1, -1, 1, 9)).squeeze(2)
    x, y, z, yaw, pitch, duck, team, health, air = ego.unbind(-1)
    co, si = yaw.deg2rad().cos(), yaw.deg2rad().sin()
    delta = ego[..., :5].diff(dim=1, prepend=ego[:, :1, :5])
    dx, dy, dz = delta[..., :3].unbind(-1)
    turn = (delta[..., 3:]+180) % 360 - 180
    motion = torch.stack(((dx*co+dy*si)/16, (dy*co-dx*si)/16, dz/16, duck, air), -1)
    motion = torch.cat((motion, turn.sign()*turn.abs().log1p(), turn.tanh()), -1)
    pose = torch.stack((x/2000, y/2000, z/300, co, si, pitch/45, team-2, health/100), -1)

    rx, ry, rz = (players[..., :3] - ego[:, :, None, :3]).unbind(-1)
    forward = rx*co[..., None] + ry*si[..., None]
    left = ry*co[..., None] - rx*si[..., None]
    dist = (rx.square()+ry.square()+rz.square()).sqrt().clamp_min(1.)
    others = torch.stack((forward/dist, left/dist, rz/dist, dist/2000, (dist/100).log(),
                          (players[..., 6] == team[..., None]).float(), players[..., 7]/100,
                          players[..., 5], players[..., 8]), -1)
    valid = (players[..., 7] > 0) & (torch.arange(10, device=states.device) != slot)
    return motion, pose, others, valid


class Teacher(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        c = Config(width=384, layers=4, heads=6, kv=2, ff=1024)
        self.project = nn.Sequential(nn.Linear(17, 384), nn.SiLU(), nn.Linear(384, 384))
        self.others = nn.Sequential(nn.Linear(9, 128), nn.SiLU(), nn.Linear(128, 384))
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.final = nn.RMSNorm(384, eps=1e-6)
        self.register_buffer("freq", 10000 ** (-torch.arange(0, c.dim, 2).float()/c.dim))
        self.planner = Planner(c.width)

    def observe(self, states):
        motion, pose, others, valid = state_features(states)
        if self.mode == "motion":
            return self.from_motion(motion)
        return self.encode(motion, pose, others, valid)

    def from_motion(self, motion):
        if self.mode != "motion":
            raise ValueError("this checkpoint requires more than motion")
        return self.encode(motion, motion.new_zeros(*motion.shape[:-1], 8))

    def encode(self, motion, pose, others=None, valid=None):
        x = self.project(torch.cat((motion, pose), -1)).float()
        if self.mode == "scene":
            x = x + self.others(others).masked_fill(~valid[..., None], 0.).sum(-2)/3
        phase = torch.arange(x.size(1), device=x.device)[:, None]*self.freq
        cos, sin = phase.cos(), phase.sin()
        for block in self.blocks:
            x = block(x, cos, sin, None)
        return self.final(x)


def train(args):
    torch.manual_seed(args.seed)
    model = Teacher(args.mode).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=True, capturable=True)
    # The four original ranks concatenate to 28 shuffled scene clips and 4 local clips.
    pool = Mixed(args.snapshot, args.video, 32, 4, args.seed, 0, 1, args.native)
    state = torch.empty(32, 64, 108, device="cuda")
    mouse = torch.empty(32, 64, 4, 2, device="cuda")
    keys = torch.empty(32, 64, 4, 11, device="cuda", dtype=torch.bool)
    mask = torch.empty(32, 64, 1, device="cuda", dtype=torch.bool)

    def update():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model.observe(state)
            loss = model.planner.loss(h, pack(labels(mouse, keys)), mask).sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        return loss.detach()

    stats = torch.empty(args.steps, device="cuda")
    for step in range(args.steps):
        s, _, m, k = pool.get(step, state_only=True)
        # Reproduce the per-rank masks, rearranged in the order returned by Mixed.
        masks = np.stack([np.random.default_rng([args.seed, step, i]).random((8, 64, 1)) < .5
                          for i in range(4)])
        order = np.concatenate((masks[:, :-1].reshape(28, 64, 1), masks[:, -1]))
        for dst, src in zip((state, mouse, keys, mask), (s, m, k, torch.from_numpy(order)), strict=True):
            dst.copy_(src, non_blocking=True)
        if step == 12:
            graph = capture(update)
            torch.cuda.synchronize()
            start = time.perf_counter()
        stats[step].copy_(update() if step < 12 else graph())
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    if not stats.isfinite().all() or opt.state[next(model.parameters())]["step"].item() != args.steps:
        raise RuntimeError("invalid teacher updates")
    report(stage="teacher", mode=args.mode, seed=args.seed, steps=args.steps, lr=args.lr,
           parameters=sum(p.numel() for p in model.parameters() if p.grad is not None),
           fps=2048*(args.steps-12)/elapsed, first=stats[12].item(), last=stats[-1].item(),
           mean=stats[12:].mean().item())
    with args.save.open("xb") as f:
        torch.save(dict(mode=args.mode, policy=model.state_dict(), steps=args.steps, seed=args.seed,
                        dataset=pool.identity, lr=args.lr), f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("snapshot", "video", "native", "save"):
        p.add_argument(key, type=Path)
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--seed", type=int, default=6)
    p.add_argument("--steps", type=int, default=612)
    p.add_argument("--lr", type=float, default=1e-4)
    args = p.parse_args()
    if args.steps <= 12 or args.save.exists():
        p.error("need >12 updates and a new checkpoint path")
    with torch.cuda.stream(torch.cuda.Stream()):
        train(args)
