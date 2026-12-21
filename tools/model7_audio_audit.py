"""Compare cs2.c sound-event approximations with matching CS2 demo stereo WAVs."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import wave

from demoparser2 import DemoParser
import numpy as np
import pandas as pd
from scipy.signal import correlate
from scipy.stats import spearmanr


# play_server.cu emits a gunshot only for the consecutive IDs Glock through AWP.
GUN_IDS = "glock usp_silencer deagle ak47 m4a1 awp".split()
OTHER_GUNS = (
    "m4a1_silencer galilar famas mp9 mac10 fiveseven p250 tec9 ssg08 hkp2000 "
    "elite cz75a revolver mp7 mp5sd ump45 p90 bizon nova xm1014 mag7 sawedoff "
    "m249 negev sg556 aug g3sg1 scar20"
).split()
REL = np.arange(-12, 21)
FIELDS = ["X", "Y", "Z", "yaw", "health", "duck_amount", "is_airborne"]


def match_steps(state, truth):
    """Approximate build_ext_v2 with per-tick displacement for speed and a fresh round."""
    xy = state[:, :2]
    d = np.linalg.norm(np.diff(xy, axis=0), axis=-1)
    ok = (
        (state[1:, 4] > 0)
        & (state[:-1, 4] > 0)
        & (state[1:, 5] < 0.3)
        & (state[1:, 6] == 0)
        & (d * 64 > 130)
        & (d < 40)
    )
    crossings = np.floor(np.cumsum(np.where(ok, d, 0), dtype=float) / 74)
    pred = np.flatnonzero(np.diff(crossings, prepend=0)) + 1

    # Greedy 1:1 hits within 2 ticks. Each real step can match at most one prediction.
    def hits(shift):
        j = matched = 0
        for t in truth + shift:
            while j < len(pred) and pred[j] < t - 2:
                j += 1
            if j < len(pred) and pred[j] <= t + 2:
                matched += 1
                j += 1
        return matched

    return len(truth), len(pred), hits(0), hits(8)


def events(parser):
    ev = dict(parser.parse_events(["weapon_fire", "player_sound"]))
    shots = ev["weapon_fire"]
    steps = ev.get("player_sound")
    shots["weapon"] = shots.weapon.str.removeprefix("weapon_")
    shots = shots[shots.weapon.isin(GUN_IDS + OTHER_GUNS)].copy()
    shots["kind"] = "shot"
    if steps is not None:
        steps = steps[steps.step].copy()
        steps["weapon"], steps["kind"] = "", "step"
        x = pd.concat([shots, steps], ignore_index=True)
    else:
        x = shots
        x["radius"] = np.nan
    x = x.dropna(subset=["user_steamid"]).copy()
    x["id"] = x.user_steamid.astype("int64")
    x = x.sort_values("tick").reset_index(drop=True)
    # Study attack onsets. The next gunshot can come four or more ticks later.
    tick = x.tick.to_numpy()
    gun = (x.kind == "shot").to_numpy()
    ts = tick[gun]
    last = np.diff(ts, prepend=-1000)
    follow = np.diff(ts, append=ts[-1] + 1000)
    isolated = np.zeros(len(x), bool)
    isolated[gun] = (last > 16) & (follow >= 4)
    # Steps are quiet. Exclude all other steps within 5 ticks and shots from −18 to +8.
    isolated[~gun] = (
        (np.diff(tick, prepend=-1000)[~gun] > 5)
        & (np.diff(tick, append=tick[-1] + 1000)[~gun] > 5)
        & (ts.searchsorted(tick[~gun] - 18) == ts.searchsorted(tick[~gun] + 9))
    )
    x["isolated"] = isolated
    return x


def energy(path):
    with wave.open(str(path), "rb") as wav:
        assert wav.getparams()[:3] == (2, 2, 44100)
        n = wav.getnframes()
        samples = np.frombuffer(wav.readframes(n), "<i2").reshape(-1, 2)
        edges = np.arange(n * 64 // 44100) * 44100 // 64
    return (
        samples,
        np.add.reduceat(np.square(samples.astype(np.float32) / 32768.0), edges, axis=0)[:-1]
        / np.diff(edges)[:, None],
    )


def inventory(root, clips):
    """Spot-check one complete post-freeze clip per training demo for channel duplication."""
    seen = set()
    counts = defaultdict(int)
    for r in clips:
        if r["demo"] in seen or r["stop"] - r["freeze"] < 640:
            continue
        seen.add(r["demo"])
        with wave.open(str((root / r["video"]).with_suffix(".wav")), "rb") as wav:
            assert wav.getparams()[:3] == (2, 2, 44100)
            wav.setpos((r["freeze"] - r["start"]) * 44100 // 64)
            pcm = np.frombuffer(
                wav.readframes((r["stop"] - r["freeze"]) * 44100 // 64), "<i2"
            ).reshape(-1, 2)
        if not np.any(pcm):
            counts["silent"] += 1
        elif np.array_equal(pcm[:, 0], pcm[:, 1]):
            counts["mono"] += 1
        else:
            counts["stereo"] += 1
    print("first eligible clip per training demo", len(seen), dict(counts))


def ear_delay(samples, tick):
    # The pilot found the strongest median rise within one to two ticks.
    # Positive lag corresponds to a leading right ear. Estimate within ±1 ms.
    x = samples[(tick + 1) * 44100 // 64 : (tick + 5) * 44100 // 64].astype(np.float32)
    x -= x.mean(0)
    z = correlate(x[:, 0], x[:, 1], method="fft")
    i = len(x) - 1
    return int(np.argmax(z[i - 44 : i + 45])) - 44


def analyze(root, clips, rounds):
    demo = clips[0]["demo"]
    parser = DemoParser(str(root / "demos" / (demo + ".dem")))
    events_all = events(parser)
    has_steps = (events_all.kind == "step").any()
    pose = parser.parse_ticks(FIELDS)
    pose = pose.groupby("steamid")
    states = {}
    for sid, df in pose:
        # Keep the Steam ID at integer precision.
        state = np.full((int(df.tick.max()) + 1, 7), np.nan, np.float32)
        state[df.tick] = df[FIELDS].to_numpy(dtype=np.float32)
        states[int(sid)] = state
    counts = defaultdict(int)
    counts["demos"] = 1
    counts["missing_step_events"] = int(not has_steps)
    metrics, waves = [], []
    selected = sorted({r["round"] for r in clips})[:rounds]
    for rnd in selected:
        records = [r for r in clips if r["round"] == rnd]
        first, end = records[0]["freeze"], max(r["stop"] for r in records)
        if end <= first + 100:
            continue
        counts["rounds"] += 1
        ev = events_all[(events_all.tick >= first) & (events_all.tick < end)]
        counts["shots"] += int((ev.kind == "shot").sum())
        counts["supported"] += int(ev.weapon.isin(GUN_IDS).sum())
        counts["steps1100"] += int((ev.radius == 1100).sum())
        counts["steps"] += int((ev.kind == "step").sum())
        for r in records:
            sid, stop = int(r["steamid"]), r["stop"]
            if stop < first + 100 or sid not in states:
                continue
            listener = states[sid]
            truth = (
                ev[(ev.kind == "step") & (ev.id == sid) & (ev.tick < stop)].tick.to_numpy() - first
            )
            if has_steps:
                steps = match_steps(listener[first:stop], truth)
                for k, v in zip(("actual", "predicted", "hits", "shifted_hits"), steps):
                    counts[k] += int(v)
            chosen = ev[ev.isolated & (ev.tick < stop - 22) & (ev.tick >= first + 12)]
            if chosen.empty:
                continue
            samples, e = energy((root / r["video"]).with_suffix(".wav"))
            counts["wavs"] += 1
            start_sample, end_sample = ((t - r["start"]) * 44100 // 64 for t in (first, stop))
            pcm = samples[start_sample:end_sample]
            if not np.any(pcm):
                counts["silent"] += 1
                continue
            if np.array_equal(pcm[:, 0], pcm[:, 1]):
                counts["mono"] += 1
                continue
            counts["stereo"] += 1
            for row in chosen.itertuples():
                t = row.tick
                pos = t - r["start"] + REL
                if pos[0] < 0 or pos[-1] >= len(e) or row.id not in states:
                    continue
                emitter = states[row.id]
                if t >= len(emitter) or t >= len(listener):
                    continue
                s, l = emitter[t], listener[t]
                if not (
                    s[4] > 0 and l[4] > 0 and np.isfinite(s[:6]).all() and np.isfinite(l[:6]).all()
                ):
                    continue
                own = sid == row.id
                dx, dy, dz = s[:3] - l[:3]
                dz += (56 if row.kind == "shot" else 0) - (64 - 18 * l[5])
                dist = np.sqrt(dx * dx + dy * dy + dz * dz)
                angle = np.deg2rad(l[3])
                pan = (dx * np.sin(angle) - dy * np.cos(angle)) / max(np.hypot(dx, dy), 0.001)
                gain = (1 if row.kind == "shot" else 0.75) / (1 + (dist / 450) ** 2)
                delay = np.nan
                if not own and abs(pan) >= 0.5 and dist <= (2800 if row.kind == "shot" else 1100):
                    delay = ear_delay(samples, t - r["start"])
                metrics.append((demo[:8], row.kind, row.weapon, own, dist, pan, gain, delay))
                waves.append(e[pos])
    print("sample", demo[:8], clips[0]["map"], dict(counts), flush=True)
    return counts, metrics, waves


def summarize(counts, metrics, waves):
    df = pd.DataFrame(
        metrics, columns=["demo", "kind", "gun", "own", "dist", "pan", "gain", "delay"]
    )
    print("totals", dict(counts))
    e = np.array(waves)
    power = e.mean(-1)
    shot = df.kind == "shot"
    local = shot & df.own & df.gun.isin(GUN_IDS)
    local_curve = np.median(10 * np.log10(1e-12 + power[local]), axis=0)
    # Estimate one alignment offset across the population, exclusively on local shots.
    peak = int(np.diff(local_curve).argmax() + 1)
    assert 5 <= peak < len(REL) - 6, "local shot peak outside alignment window"
    print("local shots", local.sum(), "median dBFS by tick", local_curve.round(1))
    print("onset tick offset", REL[peak])
    # Use one fixed window for interaural delays and channel levels.
    lag = int(np.flatnonzero(REL == 1)[0])
    a = e[:, lag : lag + 4].mean(1)
    b = e[:, lag - 5 : lag - 1].mean(1)
    df["db"] = 10 * np.log10(a.mean(1) + 1e-12)
    df["lift"] = df.db - 10 * np.log10(b.mean(1) + 1e-12)
    df["balance"] = 10 * np.log10((a[:, 1] + 1e-12) / (a[:, 0] + 1e-12))
    df["prior"] = b[:, 1] - b[:, 0]
    for kind, sel, limit in [("gun", shot & df.gun.isin(GUN_IDS), 2800), ("step", ~shot, 1100)]:
        remote = df[sel & ~df.own]
        print(kind, "local", df[sel & df.own].lift.median(), "dB rise")
        for low, high in [(0, 450), (450, 1100), (1100, 1800), (1800, 2800), (2800, 1e5)]:
            q = remote[(remote.dist >= low) & (remote.dist < high)]
            print(
                kind,
                low,
                len(q),
                "median dBFS, rise, fraction >=6 dB",
                *(round(x, 3) for x in (q.db.median(), q.lift.median(), (q.lift >= 6).mean()))
            )
        lat = remote[(remote.dist <= limit) & (remote.pan.abs() >= 0.5)]
        for label, q in [("all", lat), ("clear", lat[lat.lift >= 6])]:
            print(
                kind,
                label,
                len(q),
                "correct sign, pre, aligned dB, rank",
                *(
                    round(x, 3)
                    for x in (
                        (q.balance * q.pan > 0).mean(),
                        (q.prior * q.pan > 0).mean(),
                        (np.sign(q.pan) * q.balance).median(),
                        spearmanr(q.balance, q.pan).statistic,
                    )
                )
            )
            print(
                "per-demo side agreement",
                (q.balance * q.pan > 0).groupby(q.demo).mean().round(3).to_dict(),
            )
            print(
                "median side-aligned lag (samples), correct lag sign, zero-lag fraction",
                (q.delay * np.sign(q.pan)).median(),
                (q.delay * q.pan > 0).mean(),
                (q.delay == 0).mean(),
            )
        audible = remote[remote.dist <= limit]
        print(kind, "gain vs level rank", round(spearmanr(audible.gain, audible.db).statistic, 3))
    print("AK-47")
    ak = df[(df.gun == "ak47") & ~df.own]
    for low, high in [(0, 450), (450, 1100), (1100, 1800), (1800, 2800), (2800, 1e5)]:
        q = ak[(ak.dist >= low) & (ak.dist < high)]
        print(
            low,
            len(q),
            "median recorded dBFS and predicted relative dB",
            round(q.db.median(), 2),
            round(20 * np.log10(q.gain.median()), 2),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("/ds"))
    p.add_argument("--index", type=Path, default=Path("/work/recordings.jsonl"))
    p.add_argument(
        "--maps",
        nargs="+",
        default="de_dust2 de_ancient de_inferno de_mirage de_nuke de_overpass".split(),
    )
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--demos", type=int, default=2)
    p.add_argument("--inventory", action="store_true")
    args = p.parse_args()
    clips = [
        r
        for r in map(json.loads, args.index.read_text().splitlines())
        if r["split"] == "train" and r["freeze"]
    ]
    if args.inventory:
        return inventory(args.root, clips)
    total, metrics, waves = defaultdict(int), [], []
    for name in args.maps:
        demos = sorted({r["demo"] for r in clips if r["map"] == name})[: args.demos]
        for demo in demos:
            counts, info, e = analyze(
                args.root, [r for r in clips if r["demo"] == demo], args.rounds
            )
            for k, v in counts.items():
                total[k] += v
            metrics.extend(info)
            waves.extend(e)
    summarize(total, metrics, waves)


if __name__ == "__main__":
    main()
