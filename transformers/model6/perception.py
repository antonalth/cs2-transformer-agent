"""Locate controlled edits in recorded frames at different stages of the frozen policy."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .benchmark import report
from .loop import load
from .policy import Config, RegionalRead


def edit(rgb, generator):
    """Balanced random tile, offset within tile, polarity and diameter. One disk per frame."""
    b, h, w, _ = rgb.shape
    if (h, w) != (240, 320):
        raise ValueError("expected 320x240")
    def draw(n):
        return torch.randint(n, (b,), device=rgb.device, generator=generator)
    tile = draw(12)
    cx = (tile % 4)*80 + 8 + draw(64)
    cy = (tile // 4)*80 + 8 + draw(64)
    radius = 3 + draw(2)*4
    x = torch.arange(w, device=rgb.device) - cx[:, None]
    y = torch.arange(h, device=rgb.device) - cy[:, None]
    mask = x[:, None].square() + y[:, :, None].square() <= radius[:, None, None].square()
    change = mask * ((draw(2)*2-1)*48)[:, None, None]
    return (rgb.int()+change[..., None]).clamp(0, 255).byte(), tile, radius*2


def tiles(x):
    return x.unflatten(1, (3, 5, 4, 5)).transpose(2, 3).reshape(len(x), 12, 25, -1)


class Global(nn.Module):
    """Three trainable global queries with positional embeddings, as in the policy."""
    def __init__(self):
        super().__init__()
        self.position = nn.Parameter(torch.randn(1, 300, 384)*.02)
        self.queries = nn.Parameter(torch.randn(1, 3, 768)*.02)
        self.norm = nn.LayerNorm(384)
        self.pool = nn.MultiheadAttention(768, 12, kdim=384, vdim=384, batch_first=True)
        self.score = nn.Sequential(nn.LayerNorm(2304), nn.Linear(2304, 256), nn.GELU(), nn.Linear(256, 12))

    def forward(self, x):
        x = self.norm(x) + self.position
        z = self.pool(self.queries.expand(len(x), -1, -1), x, x, need_weights=False)[0]
        return self.score(z.flatten(1))


class Spatial(nn.Module):
    """Score each region with shared weights, or score each patch and take regional maxima."""
    def __init__(self, mode, width):
        super().__init__()
        self.mode = mode
        if mode == "attention":
            self.reader = RegionalRead(Config())
            # Shared query across images, the trained policy uses its decision token instead.
            del self.reader.out
            self.query = nn.Parameter(torch.randn(1, 768)*.02)
            width = 128
        self.score = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128), nn.GELU(), nn.Linear(128, 1))

    def forward(self, x):
        if self.mode == "attention":
            x = self.reader.read(self.query.expand(len(x), -1), F.layer_norm(x, (384,)))
        score = self.score(x).squeeze(-1)
        if self.mode == "patch":
            score = tiles(score).amax(2).squeeze(-1)
        return score


@torch.no_grad()
def extract(video, vision, policies, split, seed):
    data = np.load(video / split / "rgb.npy", mmap_mode="r", allow_pickle=False)
    stride = 4 if split == "train" else 2
    gen = torch.Generator(device="cuda").manual_seed(seed)
    rows = []
    for i in range(0, len(data), 4):
        rgb = torch.tensor(data[i:i+4, ::stride], device="cuda").flatten(0, 1)
        changed, tile, size = edit(rgb, gen)
        clean = vision(rgb)
        patches = vision(changed)
        oracle = tiles((patches-clean).square().mean(-1)).amax(2).squeeze(-1)
        result = dict(tile=tile, size=size, paired=oracle.argmax(1), patch=patches.half())
        # Isolate single-frame vision. No temporal context or motion metadata.
        n = len(rgb)
        for key, policy in policies.items():
            def capture_pool(module, inputs, output):
                result[key+"_pool"] = output[0].flatten(1).float()

            def capture_region(module, inputs):
                result["region_tokens"] = inputs[0].view(n, 12, 128).float()

            hooks = [policy.pool.register_forward_hook(capture_pool)]
            if policy.c.regions:
                hooks.append(policy.regions.out.register_forward_pre_hook(capture_region))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = policy.observe(patches[:, None], patches.new_zeros(n,1,2,1500),
                                   torch.zeros(n,1,device="cuda",dtype=torch.bool),
                                   motion=patches.new_zeros(n,1,policy.c.motion_dim) if policy.c.motion else None)
                result[key+"_decision"] = h[:, 0].float()
            for hook in hooks:
                hook.remove()
        rows.append(result)
    return {k: torch.cat([r[k] for r in rows]) for k in rows[0]}


def score(name, pred, dev, **kwargs):
    hit = (pred == dev["tile"]).float()
    report(stage="localize", readout=name, n=len(hit), accuracy=hit.mean().item(),
           small=hit[dev["size"] == 6].mean().item(), large=hit[dev["size"] == 14].mean().item(), **kwargs)


def run(args):
    from transformers import AutoModel
    from .vision import FrozenSmall
    vision = FrozenSmall(AutoModel.from_pretrained(args.vision, local_files_only=True).cuda().eval())
    policies = {"base": load(args.base), "regional": load(args.regional)}
    if not policies["regional"].c.regions or policies["base"].c.regions:
        raise ValueError("expected baseline followed by regional checkpoint")
    train = extract(args.video, vision, policies, "train", args.seed)
    dev = extract(args.video, vision, policies, "dev", args.seed+1)
    score("paired", dev["paired"], dev, seed=args.seed)
    for name in ("base_pool", "base_decision", "regional_pool", "regional_decision",
                 "region_tokens", "attention", "patch", "global"):
        torch.manual_seed(args.seed)
        key = "patch" if name in ("attention", "global") else name
        x, y = train[key], train["tile"]
        d = x.size(-1)
        if name == "global":
            model = Global()
        elif x.ndim == 3:
            model = Spatial(name, d)
        else:
            model = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 256), nn.GELU(), nn.Linear(256, 12))
        model.cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=.001, fused=True)
        for _ in range(args.epochs):
            for idx in torch.randperm(len(x), device="cuda").split(256):
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = F.cross_entropy(model(x[idx].float()), y[idx])
                loss.backward()
                opt.step()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            pred = torch.cat([model(xb.float()).argmax(1) for xb in dev[key].split(256)])
            score(name, pred, dev, train=len(x), seed=args.seed, epochs=args.epochs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("vision", "video", "base", "regional"):
        p.add_argument(key, type=Path)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--epochs", type=int, default=12)
    run(p.parse_args())
