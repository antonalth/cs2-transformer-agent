"""Measure action, future pose and camera trajectory coverage in Model 6 scenes."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np


def yaw_coverage(yaw, live, valid, history):
    """Compare sparse labels to 16 Hz horizontal view excursions over two seconds."""
    # One anchor per second in each contiguous scene run. Overlaps are intentional.
    anchors = np.flatnonzero((history[32:] >= 32) & (history[:-32] % 16 == 0))
    rows, slots = np.where(valid[anchors] & live[anchors + 32])
    samples = anchors[rows, None] + np.arange(33)
    continuous = live[samples, slots[:, None]].all(axis=1)
    angles = yaw[samples, slots[:, None]][continuous]
    distance = np.abs((angles - angles[:, :1] + 180) % 360 - 180)
    turned = distance >= 30
    any_turn = turned.any(1)
    stats = Counter(
        yaw_windows=len(distance),
        yaw_turn_16hz=int(any_turn.sum()),
        yaw_turn_first_half_second_only=int(turned[:, 8].sum()),
        yaw_turn_endpoint_only=int(turned[:, 32].sum()),
        yaw_turn_2hz=int(turned[:, 8::8].any(1).sum()),
        yaw_turn_4hz=int(turned[:, 4::4].any(1).sum()),
        yaw_turn_8hz=int(turned[:, 2::2].any(1).sum()),
        yaw_return_within_10=int((any_turn & (distance[:, -1] <= 10)).sum()),
    )
    # Compare total horizontal travel to quantify motion lost between knots.
    for hz in (2, 4, 8, 16):
        diff = np.diff(angles[:, ::16 // hz], axis=1)
        arc = np.abs((diff + 180) % 360 - 180)
        stats[f"yaw_degrees_{hz}hz"] = float(arc.sum(dtype=np.float64))
    return stats


def count(row, root):
    with np.load(root / row["file"], allow_pickle=False) as data:
        valid = data["valid"].all(-1)
        p = data["players"].reshape(len(valid), 10, 9)
        tick, rd, ids = data["tick"], data["round"], data["steamid"]
    team, live = p[..., 6], p[..., 7] > 0
    assert valid.sum() == row["frames"], row["file"]
    assert np.all(~valid | (live & ((team == 2) | (team == 3))))
    # A missing scene, round change or roster change breaks the planning window.
    boundary = (np.diff(tick) != 4) | (np.diff(rd) != 0) | (ids[1:] != ids[:-1]).any(1)
    idx = np.arange(len(tick))
    history = idx - np.maximum.accumulate(np.where(np.r_[True, boundary], idx, -1))
    result = Counter(demos=1, actions=int(valid.sum()), scenes=len(tick))
    result.update(yaw_coverage(p[..., 3], live, valid, history))
    for side in (2, 3):
        ours = live & (team == side)
        alive = ours.sum(1)
        enemies = (live & (team == 5 - side)).sum(1)
        labelled = ours & valid
        n = labelled.sum(1)
        assert np.all(alive <= 5)
        # Count POVs, so a 3v1 scene contributes up to three labels for the three.
        counts = np.bincount(6 * alive + enemies, weights=n, minlength=36).reshape(6, 6)
        for k in range(1, 6):
            for other in range(6):
                result[f"actions_{k}v{other}"] += int(counts[k, other])
        result["live_without_action"] += int((alive - n).sum())
        result["surviving_team_drops"] += int(
            ((alive[1:] < alive[:-1]) & (alive[1:] > 0) & ~boundary).sum()
        )
        result["five_labelled_now"] += 5 * int((n == 5).sum())
        streak = idx - np.maximum.accumulate(np.where(n != 5, idx, -1))
        for seconds in (1, 2, 5, 10, 20, 30):
            offset = seconds * 16
            contiguous = history[offset:] >= offset
            start = labelled[:-offset] & contiguous[:, None]
            result[f"continuous_{seconds}s"] += int(start.sum())
            result[f"own_pose_{seconds}s"] += int((start & ours[offset:]).sum())
            # Include both endpoints in the strict five-player comparison.
            dense = contiguous & (streak[offset:] > offset)
            result[f"five_labelled_through_{seconds}s"] += 5 * int(dense.sum())
    assert sum(v for k, v in result.items() if k.startswith("actions_")) == result["actions"]
    return row["map"], result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("scenes", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    rows = [r for r in json.loads(args.index.read_text()) if r["split"] == "train"]
    if not rows:
        parser.error("No training demos in index")
    groups = {}
    with ThreadPoolExecutor(args.workers) as pool:
        for name, result in pool.map(partial(count, root=args.scenes), rows):
            for key in ("all", name):
                groups.setdefault(key, Counter()).update(result)
    print(json.dumps(groups, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
