"""Can pixels recover the structured motion teacher's inputs on held-out recordings?"""
import argparse
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from .benchmark import report
from .loop import load
from .mixed import Video
from .motion import Motion, DIM
from .plan import pack
from .plan_score import metrics, rollout
from .policy import labels
from .teacher import state_features, Teacher


@torch.no_grad()
def extract(video, vision, policies):
    flow = Motion("cuda", grid=True)
    rows = []
    for i in range(0, len(video.rgb), 8):
        batch = torch.tensor(video.rgb[i:i+8], device="cuda")
        grid = torch.stack([flow.clip(rgb) for rgb in batch])
        patches = torch.stack([vision(rgb) for rgb in batch])
        audio = patches.new_zeros(*patches.shape[:2], 2, 1500)
        present = torch.zeros(patches.shape[:2], dtype=torch.bool, device="cuda")
        features = dict(flow=grid[..., -DIM:], grid=grid)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for name, model in policies.items():
                cue = grid[..., -model.c.motion_dim:] if model.c.motion else None
                h = model.observe(patches, audio, present, motion=cue)
                features[name] = h.float()
                features[name+"_grid"] = torch.cat((h.float(), features["grid"]), -1)
        rows.append(features)
    targets = state_features(torch.tensor(video.states, device="cuda"))[0]
    return {key: torch.cat([r[key] for r in rows]) for key in rows[0]}, targets


class Recovery(nn.Module):
    """Four input frames per prediction, no future context."""
    def __init__(self, x):
        super().__init__()
        self.register_buffer("center", x.mean((0, 1)))
        self.register_buffer("scale", x.std((0, 1)).clamp_min(.01))
        self.embed = nn.Sequential(nn.Linear(x.size(-1), 256), nn.SiLU())
        self.model = nn.Sequential(nn.Linear(4*256, 256), nn.SiLU(), nn.Linear(256, 9))

    def forward(self, x):
        h = self.embed((x-self.center)/self.scale)
        z = F.pad(h, (0, 0, 3, 0)).unfold(1, 4, 1).flatten(2)
        out = self.model(z).float()
        return torch.cat((torch.zeros_like(out[:, :1]), out[:, 1:]), 1)


def fit(x, target, epochs, seed):
    torch.manual_seed(seed)
    net = Recovery(x).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.001, fused=True)
    for _ in range(epochs):
        for idx in torch.randperm(len(x), device="cuda").split(32):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.smooth_l1_loss(net(x[idx])[:, 1:], target[idx, 1:], beta=.2)
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def evaluate(teacher, estimate, truth, mouse, target, name, seed):
    def r2(a, b):
        a, b = a[:, 1:], b[:, 1:]
        error = (a-b).square().mean((0, 1))
        return (1-error/b.var((0, 1), correction=0)).tolist()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = teacher.from_motion(estimate)
        idle = torch.ones((*h.shape[:2], 1), device=h.device, dtype=torch.bool)
        loss = teacher.planner.loss(h, target, idle).sum().item()
        torch.manual_seed(6210)
        pred = rollout(teacher, h, 8, "cool")
        report(stage="recovery", readout=name, seed=seed, r2=r2(estimate, truth), idle_loss=loss,
               **metrics(pred, mouse, target))


def run(args):
    from transformers import AutoModel
    from .vision import FrozenSmall
    vision = FrozenSmall(AutoModel.from_pretrained(args.vision, local_files_only=True).cuda().eval())
    policies = {p.stem+"_policy" if p.stem in ("flow", "grid", "exact") else p.stem: load(p)
                for p in args.checkpoints}
    names = set(policies)
    if len(names) != len(args.checkpoints) or names.intersection(k+"_grid" for k in names):
        raise ValueError("choose distinct checkpoint names for recovery experiments")
    state = torch.load(args.teacher, map_location="cpu", weights_only=True)
    teacher = Teacher(state["mode"]).cuda().eval().requires_grad_(False)
    teacher.load_state_dict(state["policy"])
    video = Video(args.video/"dev", args.native)
    train, y = extract(Video(args.video/"train"), vision, policies)
    dev, truth = extract(video, vision, policies)
    mouse = torch.tensor(video.mouse, device="cuda")
    target = pack(labels(mouse, torch.tensor(video.keys, device="cuda")))
    evaluate(teacher, truth, truth, mouse, target, "exact", args.seed)
    for name in train:
        model = fit(train[name], y, args.epochs, args.seed)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            estimate = model(dev[name])
        evaluate(teacher, estimate, truth, mouse, target, name, args.seed)
        if args.save:
            with (args.save / (name+".pt")).open("xb") as f:
                torch.save(dict(model=model.state_dict(), seed=args.seed, epochs=args.epochs), f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("vision", "video", "native", "teacher"):
        p.add_argument(key, type=Path)
    p.add_argument("checkpoints", type=Path, nargs="+")
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--save", type=Path)
    args = p.parse_args()
    if args.save:
        args.save.mkdir(exist_ok=False)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)
