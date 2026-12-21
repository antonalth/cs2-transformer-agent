"""Cache paired Dust II clips for repeatable mixed BC and offline transfer tests."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from .bc import scene_batch, training_groups, is_training
from .data import recordings, frames
from .render import Replay
from .replay import convert


def aligned(demo, pool, limit, rng):
    rng.shuffle(pool)
    windows = demo.windows(64)
    rows, slots = windows.T
    ticks = demo.tick[rows]
    ids = demo.ids[rows, slots]
    choice, videos = [], []
    for r in pool:
        mask = (ids == r["steamid"]) & (ticks > r["start"]) & (ticks+256 < r["stop"])
        if not mask.any():
            continue
        i = rng.choice(np.flatnonzero(mask))
        start = (int(ticks[i]) - r["start"])//2
        choice.append(windows[i])
        videos.append((r["video"], start))
        if len(choice) == limit:
            break
    if not choice:
        raise ValueError("no aligned dev or train clips")
    return np.stack(choice), videos


def prepare(root, work, dest, workers):
    dest.mkdir(parents=True, exist_ok=False)
    known = training_groups(work)
    train = {Path(m["source"]).stem: work / "scenes" / m["file"]
             for m in map(json.loads, (work / "conversions.jsonl").read_text().splitlines())}
    for split, limit in (("dev", 64), ("train", 128)):
        rng = np.random.default_rng(42)
        groups = defaultdict(list)
        for r in recordings(work, split, "de_dust2"):
            if split == "dev" or r["demo"] in train:
                groups[r["demo"]].append(r)
        jobs, batches, ids = [], [], []
        for name, pool in sorted(groups.items()):
            if split == "dev":
                cache = work / "dev_scenes"
                cache.mkdir(exist_ok=True)
                path = convert(root / "demos" / (name+".dem"), cache)
            else:
                path = train[name]
            demo = Replay(path)
            if demo.map != "de_dust2" or is_training(demo, known) != (split == "train"):
                raise ValueError(f"unexpected roster or map for {name}")
            choice, videos = aligned(demo, pool, limit, rng)
            (states, _, _, moves, keys), identities = scene_batch(demo, choice, 64)
            jobs.extend(videos)
            batches.append((states, moves, keys))
            ids.extend(identities)
        directory = dest / split
        directory.mkdir()
        rgb = np.lib.format.open_memmap(directory / "rgb.npy", mode="w+", dtype="u1",
                                        shape=(len(jobs), 64, 240, 320, 3))

        def decode(i):
            video, start = jobs[i]
            rgb[i] = frames(root / video, start, 64, stride=2)[0]

        with ThreadPoolExecutor(workers) as pool:
            for n, _ in enumerate(pool.map(decode, range(len(jobs))), 1):
                if n % 64 == 0:
                    print(split, n, len(jobs), flush=True)
        rgb.flush()
        del rgb
        for key, vals in zip(("states", "mouse", "keys"), zip(*batches), strict=True):
            np.save(directory / (key+".npy"), np.concatenate(vals))
        (directory / "clips.json").write_text(json.dumps(list(zip(ids, jobs))))
        print(split, len(jobs), "clips", len(groups), "demos", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--workers", type=int, default=8)
    prepare(**vars(p.parse_args()))
