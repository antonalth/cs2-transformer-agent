"""Small single-device behavioral cloning pilot on real recordings or direct renders."""
import argparse
from contextlib import ExitStack
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from .data import BITS, clip, recordings, ticks
from .policy import Policy, labels, bc_loss
from .render import BACKENDS, Renderer, Replay
from .index import digest
from .replay import SCHEMA


def training_groups(work):
    manifest = json.loads((work / "splits.json").read_text())
    return {manifest["groups"][d]: split for d, split in manifest["split"].items()}


def is_training(demo, known):
    # Reserve 10% of entirely new rosters for development. Never move a
    # known roster out of its original partition.
    groups = {digest(json.dumps(ids.tolist()).encode()) for ids in np.unique(demo.ids, axis=0)}
    return all(known.get(g, "dev" if int(g, 16) % 10 == 0 else "train") == "train" for g in groups)


def replay_batches(source, work, name, batch, length, rng):
    """Shuffle files each pass, holding only one map-matched demo in memory."""
    known = training_groups(work)
    files = sorted(source.glob(f"*-v{SCHEMA}-*.npz")) if source.is_dir() else [source]
    while True:
        yielded = False
        for index in rng.permutation(len(files)):
            demo = Replay(files[index])
            if demo.map != name:
                continue
            if not is_training(demo, known):
                continue
            windows = demo.windows(length)
            rng.shuffle(windows)
            for i in range(0, len(windows)-batch+1, batch):
                yielded = True
                yield scene_batch(demo, windows[i:i+batch], length)
        if not yielded:
            raise ValueError(f"no eligible {name} training scenes for this batch size")


def real_batch(root, pool, batch, length, rng, offset):
    samples, identity = [], []
    for i in rng.permutation(len(pool)):
        rec = pool[i]
        first = int(rng.integers((rec["freeze"]-rec["start"])//2 + 32,
                                 (rec["stop"]-rec["start"])//2 - 2*length-8))
        t = rec["start"] + 2*first + offset
        mouse, keys = ticks(root, rec, t, t + 4*length)
        if not np.isfinite(mouse).all():
            continue
        rgb, audio, present = clip(root, rec, first, length)
        samples.append((torch.from_numpy(rgb), torch.from_numpy(audio), torch.from_numpy(present),
                        torch.from_numpy(mouse.reshape(length, 2, 2, 2).sum(2)),
                        torch.from_numpy(keys.reshape(length, 2, 2, -1).any(2))))
        identity.append((rec["video"], first))
        if len(samples) == batch:
            return [torch.stack(items) for items in zip(*samples)], identity
    raise ValueError("insufficient valid training windows")


def scene_batch(replay, choice, length):
    batch = len(choice)
    rows = choice[:, :1] + np.arange(length)
    slots = np.broadcast_to(choice[:, 1:], rows.shape)
    inputs = replay.pack(rows, slots)
    mouse = replay.mouse[rows, slots]
    keys = replay.buttons[rows, slots]
    keys = ((keys[..., None] >> np.asarray(BITS, np.uint64)) & 1).astype(bool)
    identity = [(replay.sha, int(replay.tick[i]), int(replay.ids[i, s])) for i, s in choice]
    return [inputs, torch.zeros(batch, length, 2, 1500), torch.zeros(batch, length, dtype=torch.bool),
            torch.from_numpy(mouse), torch.from_numpy(keys)], identity


@torch.no_grad()
def encode(vision, x, render):
    b, t = x.shape[:2]
    output = []
    mean = torch.tensor([.485, .456, .406], device=x.device).view(1, 3, 1, 1)
    std = torch.tensor([.229, .224, .225], device=x.device).view(1, 3, 1, 1)
    for chunk in x.flatten(0, 1).split(32):
        rgb = chunk if render is None else render(chunk)
        pixels = rgb.permute(0, 3, 1, 2).float()/255
        patches = vision(pixel_values=(pixels-mean)/std).last_hidden_state
        output.append(patches[:, -300:])
    return torch.cat(output).unflatten(0, (b, t))


def run(args):
    from transformers import AutoModel

    device = torch.device(args.device)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    vision = AutoModel.from_pretrained(args.vision, local_files_only=True).eval().requires_grad_(False).to(device)
    model = Policy().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=device.type == "cuda")
    counts = [sum(p.numel() for p in module.parameters()) for module in (vision, model)]
    report = dict(vision=counts[0], policy=counts[1], total=sum(counts), runs=[],
                  config=asdict(model.c), options={k: str(v) for k, v in vars(args).items()})
    print(f"vision={counts[0]} policy={counts[1]} total={sum(counts)}", flush=True)
    with ExitStack() as stack:
        render = None
        if args.scene:
            if not args.asset or device.type != "cuda":
                raise ValueError("scene needs a matching --asset and CUDA")
            batches = replay_batches(args.scene, args.work, args.map, args.batch, args.frames, rng)
            render = stack.enter_context(Renderer(args.library, args.asset, args.map, 32, backend=args.backend))
        else:
            pool = [r for r in recordings(args.work, "train", args.map)
                    if r["freeze"] and r["stop"] - r["freeze"] > 4*args.frames + 128]
        for step in range(args.steps + 1):
            if step == 0 or not args.overfit:
                if render is None:
                    items, identity = real_batch(args.root, pool, args.batch, args.frames, rng, args.offset)
                else:
                    items, identity = next(batches)
                x, audio, flag, mouse, keys = [v.to(device) for v in items]
                target = labels(mouse, keys)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    features = encode(vision, x, render)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(features, audio, flag, target[0])
                losses = bc_loss(logits, target)
            if not torch.isfinite(losses).all():
                raise RuntimeError("nonfinite losses")
            row = dict(step=step, loss=losses.sum().item(), heads=losses.tolist(), samples=identity)
            report["runs"].append(row)
            print(f"step={step} loss={row['loss']:.5f}", flush=True)
            if step < args.steps:
                losses.sum().backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
    args.report.write_text(json.dumps(report, indent=2))
    if args.save:
        with args.save.open("xb") as f:
            torch.save(dict(policy=model.state_dict(), report=report), f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("vision", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--scene", type=Path)
    p.add_argument("--backend", choices=BACKENDS, default="native")
    p.add_argument("--asset", type=Path)
    p.add_argument("--library", type=Path, default=Path("libm6render.so"))
    p.add_argument("--map", default="de_dust2")
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--offset", type=int, default=0, choices=range(-4, 5),
                   help="first label tick relative to nominal recording frame, real video only")
    p.add_argument("--seed", type=int, default=6)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--overfit", action="store_true", help="reuse one batch and its frozen features")
    p.add_argument("--save", type=Path)
    args = p.parse_args()
    if args.steps < 0 or args.batch < 1 or not 1 <= args.frames <= 64:
        p.error("expected nonnegative updates, positive batch size and 1 to 64 frames")
    run(args)
