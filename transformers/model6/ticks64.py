"""Reparse the pinned demos for native 64 Hz controls, verifying the existing 32 Hz labels."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from .replay import extract


def build(job):
    from demoparser2 import DemoParser
    scene, raw, dest = job
    sha = scene.name.split("-")[0]
    target = dest / (sha+".npz")
    if target.exists():
        return sha
    with raw.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError(f"source mismatch {raw}")
    arrays = extract(DemoParser(str(raw)), native=True)
    with np.load(scene, allow_pickle=False) as old:
        for key in ("tick", "round", "steamid", "valid", "mouse", "buttons"):
            np.testing.assert_array_equal(arrays[key], old[key], err_msg=str(scene))
    with tempfile.NamedTemporaryFile(dir=dest) as tmp:
        np.savez(tmp, sha=sha, tick=arrays["tick"], ids=arrays["steamid"],
                 mouse=arrays["delta64"], buttons=arrays["buttons64"])
        tmp.flush()
        target.hardlink_to(tmp.name)
    return sha


def main(args):
    out = args.dest
    out.mkdir(exist_ok=True, parents=True)
    jobs = {}
    manifest = json.loads((args.snapshot / "manifest.json").read_text())
    for split in ("train", "dev"):
        for r in manifest[split]:
            sha = r["sha256"]
            jobs[sha] = args.snapshot / split / r["file"], args.archive / "demos" / (sha+".dem"), out
        for (sha, _, _), (video, _) in json.loads((args.video / split / "clips.json").read_text()):
            if sha not in jobs:
                folder = args.work / ("scenes" if split == "train" else "dev_scenes")
                scene, = folder.glob(sha+"-v4-*.npz")
                jobs[sha] = scene, args.data / "demos" / (Path(video).parts[1]+".dem"), out
    with ProcessPoolExecutor(args.workers) as pool:
        for i, sha in enumerate(pool.map(build, jobs.values()), 1):
            print(i, len(jobs), sha, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("work","archive","data","snapshot","video","dest"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=6)
    main(p.parse_args())
