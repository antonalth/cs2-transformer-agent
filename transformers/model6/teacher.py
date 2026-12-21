"""Structured-state controls for the pixel planner and simulator."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .benchmark import report
from .fast import capture
from .decoder import Decoder
from .mixed import Mixed, Permutations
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


class Chunk(nn.Module):
    """Predict all four controls from state without feeding back sampled mouse bins."""
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 4*15))

    def forward(self, h):
        return self.net(h).float().unflatten(-1, (4, 15)).split((2,3,3,7), -1)

    def predict(self, h, decoder=Decoder(temp=0.), generator=None):
        return decoder(self(h), generator)

    def loss(self, h, mouse, target, live, *, axis_weight=None, counts=None):
        return self.action_loss(self(h), mouse, target, live, axis_weight=axis_weight, counts=counts)

    @staticmethod
    def action_loss(outputs, mouse, target, live, *, axis_weight=None, counts=None):
        xy, a, b, flags = outputs
        delta = F.smooth_l1_loss(xy, mouse, reduction="none", beta=.25)
        drift = ((xy-mouse)*live[..., None]).sum(-2).abs()
        if axis_weight is not None:
            delta = delta*axis_weight.unsqueeze(-2)
            drift = drift*axis_weight
        delta, drift = delta.sum(-1), drift.sum(-1)
        # DDP averages gradients. The caller supplies global denominators
        # and compensates for that average on unevenly padded rank batches.
        count = live.sum().clamp_min(1) if counts is None else counts[0]
        loss = ((delta*live).sum() + .5*drift.sum())/count
        for i, logits in enumerate((a,b)):
            y = target[..., i+2]
            use = live & (y < 3)
            denom = use.sum().clamp_min(1) if counts is None else counts[i+1]
            loss = loss + F.cross_entropy(logits.reshape(-1,3), y.masked_fill(~use,-1).flatten(),
                                          ignore_index=-1, reduction="sum")/denom
        binary = F.binary_cross_entropy_with_logits(flags, target[...,4:].float(), reduction="none")
        return loss + (binary.mean(-1)*live).sum()/count


class PlayerRead(nn.Module):
    """Pool player records with four learned, permutation-invariant attention heads."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(17, 128), nn.SiLU(), nn.Linear(128, 4*97))

    def forward(self, pose, others, valid):
        features = torch.cat((others, pose.unsqueeze(2).expand(-1,-1,10,-1)), -1)
        heads = self.net(features).float().unflatten(-1, (4,97))
        logits = heads[..., 0].masked_fill(~valid[..., None], -1e4)
        scores = logits.softmax(2).masked_fill(~valid[..., None], 0.)
        return (scores[..., None]*heads[..., 1:]).sum(2).flatten(-2)


class Teacher(nn.Module):
    def __init__(self, mode, chunk=False, players=False):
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
        if chunk:
            self.chunk = Chunk(c.width)
        else:
            self.planner = Planner(c.width)
        if players:
            if mode != "scene":
                raise ValueError("player attention requires scene features")
            self.players = PlayerRead()

    def observe(self, states):
        motion, pose, others, valid = state_features(states)
        if self.mode == "motion":
            return self.from_motion(motion)
        return self.encode(motion, pose, others, valid)

    def from_motion(self, motion):
        if self.mode != "motion":
            raise ValueError("this checkpoint requires more than motion")
        return self.encode(motion, motion.new_zeros(*motion.shape[:-1], 8))

    def encode(self, motion, pose, others=None, valid=None, cache=None):
        x = self.project(torch.cat((motion, pose), -1)).float()
        if self.mode == "scene":
            x = x + self.others(others).masked_fill(~valid[..., None], 0.).sum(-2)/3
            if hasattr(self, "players"):
                x = x + self.players(pose, others, valid)
        mask = write = None
        if cache is None:
            phase = torch.arange(x.size(1), device=x.device)[:, None]*self.freq
        else:
            kv, index = cache
            write = index[:, None] % kv.size(-2)
            mask = (torch.arange(kv.size(-2), device=x.device) <= index[:, None])[:, None, None]
            phase = index[:, None, None, None]*self.freq
            index.add_(1)
        cos, sin = phase.cos(), phase.sin()
        for i, block in enumerate(self.blocks):
            x = block(x, cos, sin, mask, None if cache is None else kv[i], write)
        return self.final(x)


class History:
    """Streaming structured observer. Store the last state for backward differences."""
    def __init__(self, model, batch, dtype=torch.bfloat16):
        self.model = model
        dev = model.freq.device
        c = model.blocks[0].c
        self.kv = torch.zeros(len(model.blocks), 2, batch, c.kv, c.context, c.dim,
                              dtype=dtype, device=dev)
        self.index = torch.zeros(batch, device=dev, dtype=torch.long)
        self.last = torch.zeros(batch, 108, device=dev)

    def step(self, state, reset):
        self.index.masked_fill_(reset, 0)
        prev = torch.where((self.index == 0)[:, None], state, self.last)
        motion, pose, others, valid = (x[:, -1:] for x in state_features(torch.stack((prev, state), 1)))
        self.last.copy_(state)
        if self.model.mode == "motion":
            pose = torch.zeros_like(pose)
        return self.model.encode(motion, pose, others, valid, (self.kv, self.index))[:, 0]


def load_teacher(path, evaluation_seed=None):
    data = torch.load(path, weights_only=True, map_location="cpu")
    if evaluation_seed in data.get("trace_seeds", ()):
        raise ValueError(f"{path.name} was trained on simulator seed {evaluation_seed}")
    model = Teacher(data["mode"], data.get("chunk", False), data.get("players", False))
    model.load_state_dict(data["policy"])
    return model.cuda().eval()


def train(args):
    torch.manual_seed(args.seed)
    model = Teacher(args.mode, args.chunk).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=True, capturable=True)
    # The four original ranks concatenate to 28 shuffled scene clips and 4 local clips.
    pool = Mixed(args.snapshot, args.video, 32, 4, args.seed, 0, 1, args.native)
    if args.limit:
        # Restrict repetitions to the initial prefix, preserving the first pass order.
        if not 0 < args.limit <= len(pool.windows):
            raise ValueError("invalid window limit")
        subset = pool.scene_idx.take(0, args.limit)
        pool.windows = pool.windows[subset]
        pool.scene_idx = Permutations(args.limit, args.seed)
        pool.scene_idx.epoch = 0
        pool.scene_idx.indices = np.arange(args.limit)
    state = torch.empty(32, 64, 108, device="cuda")
    mouse = torch.empty(32, 64, 4, 2, device="cuda")
    keys = torch.empty(32, 64, 4, 11, device="cuda", dtype=torch.bool)
    mask = torch.empty(32, 64, 1, device="cuda", dtype=torch.bool)

    def update():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model.observe(state)
            targets = pack(labels(mouse, keys))
            if args.chunk:
                loss = model.chunk.loss(h, mouse, targets, torch.ones_like(mouse[..., 0], dtype=torch.bool))
            else:
                loss = model.planner.loss(h, targets, mask).sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        return loss.detach()

    def save(path, steps):
        with path.open("xb") as f:
            torch.save(dict(mode=args.mode, policy=model.state_dict(), steps=steps, seed=args.seed,
                            dataset=pool.identity, lr=args.lr, limit=args.limit, chunk=args.chunk), f)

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
        if step+1 in args.milestones:
            save(args.save.with_suffix(f".{step+1}.pt"), step+1)
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    if not stats.isfinite().all() or opt.state[next(model.parameters())]["step"].item() != args.steps:
        raise RuntimeError("invalid teacher updates")
    report(stage="teacher", mode=args.mode, seed=args.seed, steps=args.steps, lr=args.lr, limit=args.limit, chunk=args.chunk,
           parameters=sum(p.numel() for p in model.parameters() if p.grad is not None),
           fps=2048*(args.steps-12)/elapsed, first=stats[12].item(), last=stats[-1].item(),
           mean=stats[12:].mean().item())
    save(args.save, args.steps)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("snapshot", "video", "native", "save"):
        p.add_argument(key, type=Path)
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--seed", type=int, default=6)
    p.add_argument("--steps", type=int, default=612)
    p.add_argument("--chunk", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="cap unique OpenCS2 training windows")
    p.add_argument("--milestones", type=int, nargs="+", default=[])
    p.add_argument("--lr", type=float, default=1e-4)
    args = p.parse_args()
    if args.steps <= 12 or args.save.exists():
        p.error("need >12 updates and a new checkpoint path")
    if any(not 0 < k < args.steps or args.save.with_suffix(f".{k}.pt").exists() for k in args.milestones):
        p.error("milestones require fresh paths and must precede the final step")
    with torch.cuda.stream(torch.cuda.Stream()):
        train(args)
