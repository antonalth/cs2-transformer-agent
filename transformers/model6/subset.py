"""Freeze a reproducible Dust II train/dev subset from the growing OpenCS2 archive."""
import argparse
import csv
import json
from pathlib import Path
import shutil

import numpy as np

from .bc import is_training, training_groups
from .index import digest
from .render import Replay
from .replay import SCHEMA


def rosters(demo):
    return {digest(json.dumps(row.tolist()).encode()) for row in np.unique(demo.ids, axis=0)}


def freeze(archive, work, dest, train, dev, selection=None, check=False):
    revision = json.loads((archive / "manifest.json").read_text())["sha"]
    if check:
        original = json.loads((dest / "manifest.json").read_text())
        pinned = {s: [r["sha256"] for r in original[s]] for s in ("train", "dev")}
        pinned["revision"] = original["revision"]
    elif selection:
        pinned = json.loads(selection.read_text())
    else:
        pinned = None
    if pinned is not None:
        if pinned["revision"] != revision:
            raise ValueError("archive revision differs from pinned selection")
        train, dev = len(pinned["train"]), len(pinned["dev"])
    if train < 1 or dev < 1:
        raise ValueError("specify positive train and dev demo counts")
    with (archive / "catalog.csv").open() as f:
        catalog = {row["sha256"]: row for row in csv.DictReader(f)}
    known = training_groups(work)
    # Reserve the entire HLTV series, even if a related map arrives later.
    held = {r["url"].split("/")[-2] for r in catalog.values() if r["cs10k_split"] in ("val", "test")}
    paths = sorted((archive / "scenes").glob(f"*-v{SCHEMA}-*.npz"))
    protected = {g for g, split in known.items() if split != "train"}
    selected = {"train": [], "dev": []}
    seen = set()
    for split, limit in (("dev", dev), ("train", train)):
        for path in paths:
            sha = path.name.split("-")[0]
            row = catalog[sha]
            src = row["cs10k_split"]
            if row["part"] or row["map_hint"] != "de_dust2":
                continue
            series = row["url"].split("/")[-2]
            if split == "dev":
                if src not in ("val", "test"):
                    continue
            elif src != "train" or series in held:
                continue
            elif pinned and sha not in pinned[split]:
                continue
            demo = Replay(path)
            if demo.sha != sha or demo.map != "de_dust2":
                continue
            groups = rosters(demo)
            if split == "dev":
                protected.update(groups)
                if src != "val" or groups.intersection(known) or len(selected[split]) == limit:
                    continue
                if pinned and sha not in pinned[split]:
                    continue
            elif groups & protected or not is_training(demo, known):
                if pinned:
                    print(f"excluded {sha} due to a protected roster")
                continue
            if series in seen or len(groups) != 1:
                continue
            windows = len(demo.windows(64))
            if not windows:
                continue
            seen.add(series)
            selected[split].append(dict(file=path.name, sha256=sha, series=series, roster=next(iter(groups)),
                                        windows=windows, split=src, scene_sha256=digest(path.read_bytes())))
            if split == "train" and len(selected[split]) == limit:
                break
        if len(selected[split]) != limit:
            raise ValueError(f"only {len(selected[split])} eligible {split} demos so far")
        if pinned and [row["sha256"] for row in selected[split]] != pinned[split]:
            raise ValueError(f"unexpected {split} demo hashes")
    manifest = dict(revision=revision, schema=SCHEMA, map="de_dust2", length=64, **selected)
    if check:
        if manifest != original:
            raise ValueError("the archive no longer matches the frozen subset")
        for split in selected:
            print(split, sum(1 for _ in load_split(dest, split)), "verified demos")
        return
    dest.mkdir(parents=True, exist_ok=False)
    for split, items in selected.items():
        folder = dest / split
        folder.mkdir()
        for row in items:
            shutil.copyfile(archive / "scenes" / row["file"], folder / row["file"])
        windows = sum(r["windows"] for r in items)
        print(split, len(items), "demos", windows, "windows", round(windows/900, 2), "POV-hours")
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2))


def load_split(dest, split):
    manifest = json.loads((dest / "manifest.json").read_text())
    if (manifest["schema"], manifest["map"], manifest["length"]) != (SCHEMA, "de_dust2", 64):
        raise ValueError("unsupported snapshot")
    for key in ("sha256", "series", "roster"):
        if {r[key] for r in manifest["train"]} & {r[key] for r in manifest["dev"]}:
            raise ValueError(f"train/dev overlap by {key}")
    for row in manifest[split]:
        path = dest / split / row["file"]
        if row["split"] != {"train": "train", "dev": "val"}[split] or digest(path.read_bytes()) != row["scene_sha256"]:
            raise ValueError(f"snapshot mismatch {path}")
        demo = Replay(path)
        if demo.sha != row["sha256"] or demo.map != manifest["map"] or rosters(demo) != {row["roster"]}:
            raise ValueError(f"unexpected scene identity {path}")
        yield demo


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--train", type=int, default=32)
    p.add_argument("--dev", type=int, default=4)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--selection", type=Path, help="pin source demo hashes and revision instead of counts")
    mode.add_argument("--check", action="store_true", help="recheck existing snapshot against current archive")
    freeze(**vars(p.parse_args()))
