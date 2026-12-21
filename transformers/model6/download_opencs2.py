"""Fetch the raw .dem entries in a pinned OpenCS2 Hub manifest, resuming partial files."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import subprocess
import time
from urllib.parse import quote

REPO = "blanchon/opencs2_dataset_demo"


def entries(root):
    data = json.loads((root / "manifest.json").read_text())
    if data["id"] != REPO or not re.fullmatch("[a-f0-9]{40}", data["sha"]):
        raise ValueError("unexpected dataset or revision")
    demos = {}
    for item in data["siblings"]:
        path = item["rfilename"]
        if not path.endswith(".dem"):
            continue
        sha = item["lfs"]["sha256"]
        if (not re.fullmatch("[a-f0-9]{64}", sha) or item["size"] != item["lfs"]["size"]
                or item["size"] <= 0 or ".." in path.split("/") or not path.startswith("demos/")):
            raise ValueError(path)
        url = f'https://huggingface.co/datasets/{REPO}/resolve/{data["sha"]}/{quote(path)}'
        demos[sha] = dict(sha=sha, size=item["size"], path=path, url=url)
    if not demos:
        raise ValueError("manifest lacks demo files")
    return sorted(demos.values(), key=lambda d: "dust2" not in d["path"])


def valid(path, item):
    if path.stat().st_size != item["size"]:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == item["sha"]


def fetch(root, item):
    sha, size = item["sha"], item["size"]
    final = root / "demos" / (sha + ".dem")
    part = final.with_suffix(".dem.part")
    if final.exists():
        if valid(final, item):
            return "existing"
        raise ValueError(f"invalid existing file {final}")
    for attempt in range(10):
        while shutil.disk_usage(root).free < size + 8 * 2**30:
            print("waiting for free disk space", flush=True)
            time.sleep(120)
        if part.exists() and part.stat().st_size >= size:
            if valid(part, item):
                part.rename(final)
                return "verified"
            part.rename(part.with_suffix(f".bad-{time.time_ns()}"))
        cmd = ["curl", "-q", "--fail", "--silent", "--show-error", "--location",
               "--proto", "=https", "--connect-timeout", "30", "--max-time", "1800",
               "--speed-limit", "16384", "--speed-time", "90", "--continue-at", "-",
               "--max-filesize", str(size), "--output", str(part), "--write-out", "%{http_code}",
               item["url"] + "?download=true"]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if part.exists() and part.stat().st_size == size and valid(part, item):
            part.rename(final)
            return "verified"
        if part.exists() and (result.returncode == 33 or result.stdout == "416"
                              or part.stat().st_size >= size):
            part.rename(part.with_suffix(f".bad-{time.time_ns()}"))
        print(f"retry {sha} attempt={attempt+1} curl={result.returncode} http={result.stdout}",
              flush=True)
        delay = 300 if result.stdout == "429" else min(180, 2**(attempt+1))
        if attempt < 9:
            time.sleep(delay + random.uniform(0, 3))
    raise RuntimeError(f"failed after retries {sha}")


def main(root, workers):
    with (root / "download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        items = entries(root)
        (root / "demos").mkdir(exist_ok=True)
        start = time.monotonic()
        failures = []
        total = count = 0
        print(f"{len(items)} demos, {sum(d['size'] for d in items)} bytes", flush=True)
        with ThreadPoolExecutor(workers) as pool:
            jobs = {pool.submit(fetch, root, d): d for d in items}
            for job in as_completed(jobs):
                item = jobs[job]
                try:
                    status = job.result()
                except Exception as exc:
                    failures.append(item["sha"])
                    print("FAILED", item["sha"], exc, flush=True)
                    continue
                count += 1
                if status == "verified":
                    total += item["size"]
                print(f"{count}/{len(items)} {status} {item['sha']} {item['path']} "
                      f"{total/1e6/(time.monotonic()-start):.1f} MB/s", flush=True)
        print(f"finished {count}/{len(items)} failed={len(failures)}", flush=True)
        if failures:
            raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=4, choices=range(1, 13))
    args = p.parse_args()
    main(args.root, args.workers)
