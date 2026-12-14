"""Consume only atomically published OpenCS2 demos. Run inside the offline container."""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from .download_opencs2 import entries
from .render import Replay


def convert_one(root, out, item):
    sha = item["sha"]
    path = root / "demos" / (sha + ".dem")
    if path.stat().st_size != item["size"]:
        raise ValueError("unexpected file size")
    # Keep failures in the native parser local to the individual demo.
    result = subprocess.run([sys.executable, "-m", "model6.replay", str(path), str(out)],
                            text=True, capture_output=True, timeout=300)
    if result.returncode:
        raise RuntimeError(f"exit {result.returncode} " + (result.stdout + result.stderr)[-1500:])
    row = json.loads(result.stdout.splitlines()[-1])
    demo = Replay(out / row["file"])
    if demo.sha != sha or not np.isfinite(demo.mouse).all() or not demo.valid.any():
        raise ValueError("scene verification failed")
    row.update(windows_64=len(demo.windows(64)), original=item["path"], sha256=sha)
    return row


def downloading(root):
    with (root / "download.lock").open() as f:
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def main(root, out, workers=3):
    pending = {d["sha"]: d for d in entries(root)}
    total, done, failed = len(pending), 0, 0
    active = {}
    print(f"Watching for {total} demos", file=sys.stderr, flush=True)
    with ThreadPoolExecutor(workers) as pool:
        while pending or active:
            running = downloading(root)
            if len(active) < workers:
                for file in (root / "demos").glob("*.dem"):
                    item = pending.pop(file.stem, None)
                    if item:
                        active[pool.submit(convert_one, root, out, item)] = item
                    if len(active) == workers:
                        break
            if not active:
                if not running:
                    break
                time.sleep(2)
                continue
            completed, _ = wait(active, timeout=2, return_when=FIRST_COMPLETED)
            for job in completed:
                item = active.pop(job)
                try:
                    row = job.result()
                except Exception as exc:
                    failed += 1
                    print(json.dumps(dict(sha256=item["sha"], original=item["path"], error=str(exc))),
                          file=sys.stderr, flush=True)
                    continue
                done += 1
                print(json.dumps(row), flush=True)
                print(f"{done}/{total} ok, {failed} failed, {row['map']} {row['patch']} "
                      f"{row['windows_64']} windows {row['seconds']}s", file=sys.stderr, flush=True)
    print(f"finished {done}/{total} ok, {failed} failed, {len(pending)} missing",
          file=sys.stderr, flush=True)
    if failed or pending:
        raise SystemExit(1)


if __name__ == "__main__":
    main(Path("/input"), Path("/scenes"))
