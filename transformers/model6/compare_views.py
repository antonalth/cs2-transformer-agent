"""Compare rendered POVs with their recorded video using offset and shuffled controls."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import frames, recordings
from .render import BACKENDS, Renderer, Replay


def pairs(root, work, samples):
    rng = np.random.default_rng(42)
    recs = list(recordings(work, "train", "de_dust2"))
    for line in (work / "conversions.jsonl").read_text().splitlines():
        desc = json.loads(line)
        if desc["map"] != "de_dust2":
            continue
        demo = Replay(work / "scenes" / desc["file"])
        pool = [r for r in recs if r["demo"] == Path(desc["source"]).stem]
        rng.shuffle(pool)
        count = 0
        for r in pool:
            if not r["freeze"]:
                continue
            eligible = (demo.tick > r["freeze"]+64) & (demo.tick < r["stop"]-16)
            rows, slots = np.nonzero(eligible[:, None] & (demo.ids == r["steamid"]) & demo.valid.all(2))
            if not len(rows):
                continue
            i = rng.integers(len(rows))
            row, slot = rows[i:i+1], slots[i:i+1]
            first = (int(demo.tick[row[0]]) - r["start"])//2
            video, _ = frames(root / r["video"], first-4, 9)
            yield demo.pack(row, slot), torch.from_numpy(video)
            count += 1
            if count == samples:
                break


def edges(rgb):
    # Exclude most of the HUD, corners and lower foreground.
    x = rgb[:, 32:176, 64:288].float().mean(-1)[:, None]
    x = F.avg_pool2d(x, 4)
    high = x - F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
    return F.normalize(high.flatten(1))


@torch.inference_mode()
def run(args):
    from transformers import AutoModel
    from .vision import FrozenSmall
    vision = FrozenSmall(AutoModel.from_pretrained(args.vision, local_files_only=True).cuda().eval())
    inputs, videos = zip(*pairs(args.root, args.work, args.samples))
    real = torch.stack(videos).cuda()
    with Renderer(args.work / "build/libm6render.so", args.asset, "de_dust2", 64,
                  backend=args.backend) as render:
        rgb = torch.cat([render(x) for x in torch.cat(inputs).cuda().split(64)])
    x = edges(rgb)
    y = edges(real.flatten(0, 1)).reshape(len(rgb), 9, -1)
    scores = (x[:, None]*y).sum(-1)
    shift = scores.mean(0).argmax().item()
    shuffled = (x*y.roll(1, 0)[:, shift]).sum(-1)
    def patches(frames):
        out = torch.cat([vision(ch) for ch in frames.split(64)]).float()
        return F.normalize(out.view(len(out), 15, 20, -1)[:, 2:11, 4:18].flatten(1), dim=-1)
    sim = patches(rgb) @ patches(real[:, shift]).T
    print(json.dumps(dict(samples=len(rgb), backend=args.backend,
                          edge_by_offset=scores.mean(0).tolist(), best_offset=shift-4,
                          shuffled_edge=shuffled.mean().item(),
                          matched_cosine=sim.diag().mean().item(),
                          shuffled_cosine=sim.roll(1, 1).diag().mean().item(),
                          correct_top1=(sim.argmax(1) == torch.arange(len(rgb), device="cuda")).sum().item())))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("vision", type=Path)
    p.add_argument("asset", type=Path)
    p.add_argument("--samples", type=int, default=20, help="maximum per demo")
    p.add_argument("--backend", choices=BACKENDS, default="optix")
    run(p.parse_args())
