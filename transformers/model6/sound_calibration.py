"""Choose quiet background levels from development WAVs only."""

from collections import defaultdict
import numpy as np
from .sound_compare import db, inventory, read


def main():
    by_map = defaultdict(list)
    for clips in inventory("dev", 2):
        for r in clips:
            n = min(r["stop"] - r["freeze"], 64 * 35)
            if r["round"] > 4 or n < 64 * 10:
                continue
            x = read(r, r["freeze"], n)
            if x is None:
                continue
            x = x[: len(x) // 1500 * 1500].reshape(-1, 1500, 2)
            rms = db(np.mean(x * x, axis=(1, 2)))
            by_map[r["map"]].append(np.percentile(rms, 10))
    for k, v in sorted(by_map.items()):
        print(k, len(v), "10th percentile, dBFS", np.round(np.median(v), 2), flush=True)


if __name__ == "__main__":
    main()
