"""Compare screen translation ending at each frame i with summed demo deltas."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import wave

import numpy as np
from scipy import fft

from .data import frames, recordings, ticks

LAGS = np.arange(-8, 9)


def flow(gray):
    # Taper the central crop to suppress static HUD and borders. Phase correlation
    # estimates a dominant translation. It cannot separate rotations and strafes.
    crop = gray[:, 16:112, 16:176].astype(np.float32)
    h, w = crop.shape[1:]
    window = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    freq = fft.rfft2((crop - crop.mean((1, 2), keepdims=True)) * window)
    cross = freq[1:] * freq[:-1].conj()
    corr = fft.irfft2(cross / np.maximum(abs(cross), 1e-6))
    t = np.arange(len(corr))
    y, x = np.unravel_index(corr.reshape(len(t), -1).argmax(1), (h, w))
    peak = corr[t, y, x]

    def subpix(before, after):
        return 0.5 * (after-before) / np.maximum(2*peak - before - after, 1e-6)

    dx = (x+w//2) % w - w//2 + subpix(corr[t, y, x-1], corr[t, y, (x+1) % w])
    dy = (y+h//2) % h - h//2 + subpix(corr[t, y-1, x], corr[t, (y+1) % h, x])
    return np.stack([-dx, dy], -1), peak


def correlations(flow_xy, labels):
    # Winsorize to limit cuts and failed matches. Compute for both axes separately.
    a = flow_xy.clip(-10, 10)
    b = labels.clip(-6, 6)
    a = a - a.mean(0)
    b = b - b.mean(0)
    denom = np.sqrt((a*a).sum(0) * (b*b).sum(0))
    return (a[:, None, :] * b).sum(0) / np.maximum(denom, 1e-8)


def measure(root, rec, kind, n=128):
    start, stop, freeze = rec["start"], rec["stop"], rec["freeze"]
    first = {"death": (stop-start)//2-n-3, "transition": (freeze-start)//2-32,
             "active": (freeze-start)//2+96, "middle": (freeze+stop-2*start)//4-n//2}[kind]
    path = root / rec["video"]
    gray, count = frames(path, first, n+1, 192, 144, "gray")
    with wave.open(str(path.with_suffix(".wav")), "rb") as wav:
        duration = wav.getnframes() / wav.getframerate()
    xy, quality = flow(gray)
    base = start + 2*(first+1)
    mouse, keys = ticks(root, rec, base-8, base+2*n+8)
    indices = 2*np.arange(n)[:, None] + LAGS + 8
    labels = mouse[indices] + mouse[indices+1]
    good = np.isfinite(labels).all((1, 2)) & (quality > .07)
    if good.sum() < 12:
        raise ValueError("insufficient usable frame pairs")
    xy, labels = xy[good], labels[good]
    scores = correlations(xy, labels)
    k = keys[8:-8].reshape(n, 2, -1).any(1)
    conflicts = (k[:, 0] & k[:, 1]) | (k[:, 2] & k[:, 3])
    return dict(video=rec["video"], side=rec["side"], kind=kind, first=first,
                usable=int(good.sum()), missing_ticks=int((~np.isfinite(mouse[8:-8]).all(1)).sum()),
                conflicts=int(conflicts.sum()), key_changes=int((k[1:] != k[:-1]).any(1).sum()),
                audio_minus_video_ms=round((duration - count/32)*1000, 3),
                video_minus_demo_ticks=count*2-(rec["recorded_stop"]-start),
                rapid=int((abs(labels[:, 8, 0]) > 5).sum()),
                idle=int((labels[:, 8] == 0).all(1).sum()),
                best_dx=int(LAGS[scores[:, 0].argmax()]), scores=scores.round(4).tolist()), xy, labels


def run(root, work, per_group):
    rng = random.Random(6)
    pool = list(recordings(work, "train"))
    rng.shuffle(pool)
    results, motions, labels, errors = [], [], [], []
    seen = set()
    for side in ("CT", "T"):
        for kind in ("active", "middle", "transition", "death"):
            used = set()
            for r in pool:
                if r["side"] != side or r["video"] in seen or r["demo"] in used:
                    continue
                if not r["freeze"] or r["stop"] - r["freeze"] < 550 or r["freeze"] - r["start"] < 80:
                    continue
                if kind == "death" and r["stop"] != r["death"]:
                    continue
                try:
                    row, xy, y = measure(root, r, kind)
                except (ValueError, wave.Error, OSError) as exc:
                    errors.append([r["video"], str(exc)])
                    if len(errors) == 12 and not results:
                        raise
                    continue
                seen.add(r["video"])
                used.add(r["demo"])
                results.append(row)
                motions.append(xy)
                labels.append(y)
                if len(used) == per_group:
                    break
            print(side, kind, len(used), flush=True)
    scores = correlations(np.concatenate(motions), np.concatenate(labels))
    summary = dict(clips=len(results), demos=len({r["video"].split("/")[1] for r in results}),
                   counts={k: sum(r[k] for r in results) for k in
                           ("usable", "missing_ticks", "key_changes", "conflicts", "rapid", "idle")},
                   best_dx=Counter(r["best_dx"] for r in results),
                   percentiles_0_50_100={k: np.percentile([r[k] for r in results], [0, 50, 100]).tolist()
                                         for k in ("audio_minus_video_ms", "video_minus_demo_ticks")},
                   lags=LAGS.tolist(), scores=scores.round(4).tolist(), errors=len(errors))
    print(json.dumps(summary))
    (work / "alignment.json").write_text(json.dumps(dict(summary=summary, clips=results, errors=errors), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--per-group", type=int, default=16)
    run(**vars(p.parse_args()))
