"""Small offline transfer probe on paired rendered and recorded Dust II dev clips."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .bc import is_training, scene_batch, training_groups
from .benchmark import report
from .data import recordings, frames
from .policy import Policy, labels, bc_loss
from .prepare_video import aligned
from .render import Renderer, Replay
from .replay import convert, SCHEMA
from .vision import FrozenSmall


def prior(work):
    # Smoothed training-set marginal per control head, with the same ambiguity mask as BC.
    known = training_groups(work)
    counts = [torch.ones(n) for n in (33, 33, 3, 3)]
    pos, total = torch.ones(7), 2
    for path in sorted((work / "scenes").glob(f"*-v{SCHEMA}-*.npz")):
        demo = Replay(path)
        if demo.map != "de_dust2" or not is_training(demo, known):
            continue
        windows = demo.windows(64)
        for i in range(0, len(windows), 64):
            inputs, _ = scene_batch(demo, windows[i:i+64], 64)
            *cats, buttons = labels(*inputs[-2:])
            for c, a in zip(counts, cats, strict=True):
                c += torch.bincount(a.flatten(), minlength=len(c))[:len(c)]
            pos += buttons.sum((0, 1, 2))
            total += buttons.numel()//7
    if total == 2:
        raise ValueError("no training labels")
    return [c.log().cuda() for c in counts] + [torch.logit(pos/total).cuda()]


def dev_batches(args):
    groups = defaultdict(list)
    for r in recordings(args.work, "dev", "de_dust2"):
        groups[r["demo"]].append(r)
    rng = np.random.default_rng(42)
    cache = args.work / "dev_scenes"
    cache.mkdir(exist_ok=True)
    for name, pool in sorted(groups.items()):
        demo = Replay(convert(args.root / "demos" / (name+".dem"), cache))
        if list((args.work / "scenes").glob(demo.sha+"-*.npz")):
            raise ValueError("dev demo in training cache")
        choice, jobs = aligned(demo, pool, args.clips, rng)
        videos = [torch.from_numpy(frames(args.root / path, start + args.offset, 64, stride=2)[0])
                  for path, start in jobs]
        items, _ = scene_batch(demo, choice, 64)
        yield name, items, torch.stack(videos)


@torch.inference_mode()
def run(args):
    from transformers import AutoModel
    model = Policy().cuda().eval()
    data = torch.load(args.checkpoint, weights_only=True, map_location="cpu", mmap=True)
    config = data.get("run", {}).get("config", {})
    if config.get("history") or config.get("motion") or config.get("mouse_head", "flat") != "flat":
        raise ValueError("use score for history, motion or alternative mouse heads")
    model.load_state_dict(data["policy"])
    vision = FrozenSmall(AutoModel.from_pretrained(args.vision, local_files_only=True).cuda().eval())
    marginal = prior(args.work)
    combined = defaultdict(list)
    truth = []
    with Renderer(args.work / "build/libm6render.so", args.asset, "de_dust2", 64, backend="optix") as render:
        for name, items, videos in dev_batches(args):
            states, audio, present, mouse, keys = [x.cuda() for x in items]
            target = labels(mouse, keys)
            truth.append(target)
            report(stage="dev_sample", demo=name, clips=len(states), offset=args.offset)
            for mode in ("render", "recording"):
                x = torch.stack([vision(render(s) if mode == "render" else v.cuda())
                                 for s, v in zip(states, videos, strict=True)])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    outputs = model(x, audio, present, target[0])
                combined[mode].append(outputs)
    target = [torch.cat(a) for a in zip(*truth)]
    shape = target[0].shape
    combined["frequency"] = [[m.expand(*shape, -1) for m in marginal]]
    # Both slots are predicted at the same time. Compare to the last known slot only.
    valid = (target[2] < 3) & (target[3] < 3)
    valid[:, 0] = False
    def movement(a, b):
        return ((a == target[2]) & (b == target[3]))[valid].float().mean().item()
    report(stage="movement_controls", noop=movement(0, 0), slots=valid.sum().item(),
           previous=movement(*(a.roll(1, 1)[:, :, -1:] for a in target[2:4])))
    for mode, batches in combined.items():
        logits = [torch.cat(a) for a in zip(*batches)]
        loss = bc_loss(logits, target)
        report(stage="dev", mode=mode, heads=loss.tolist(), total=loss.sum().item(),
               movement=movement(*(a.argmax(-1) for a in logits[2:4])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("vision", type=Path)
    p.add_argument("asset", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--clips", type=int, default=64)
    p.add_argument("--offset", type=int, default=0, choices=[0, 1])
    run(p.parse_args())
