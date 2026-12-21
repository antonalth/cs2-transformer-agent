"""Compare complete simulated POV mixes with time-matched recordings of the same rounds."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time
import wave

from demoparser2 import DemoParser
import numpy as np
from scipy.signal import correlate, resample_poly
from scipy.stats import spearmanr

from .replay import FIELDS
from .sound_events import inventory, parse, Scene, Source, Strides, create_source
from .sound_prepare import MAPS
from .sound_cues import mode, version, profile

RATE = 24000
HOP = RATE // 64
DEST = Path("/reports")


def pcm16(path, signal):
    with wave.open(str(path), "wb") as f:
        f.setparams((2, 2, RATE, 0, "NONE", ""))
        f.writeframes((np.clip(signal, -1, 1) * 32767).astype("<i2").tobytes())


def read(row, t, n):
    with wave.open(str((Path("/ds") / row["video"]).with_suffix(".wav")), "rb") as f:
        if f.getparams()[:3] != (2, 2, 44100):
            raise ValueError("unsupported archival format")
        start = (t - row["start"]) * 44100 // 64
        if start < 0 or f.getnframes() < start + n * 44100 // 64:
            return None
        f.setpos(start)
        x = np.frombuffer(f.readframes((n * 44100 + 63) // 64), "<i2").reshape(-1, 2)
    if np.array_equal(x[:, 0], x[:, 1]) or not np.any(x):
        return None
    y = resample_poly(x.astype("f") / 32768, 80, 147, axis=0)
    return y[: n * HOP] if len(y) >= n * HOP else None


def db(power):
    return 10 * np.log10(1e-12 + power)


def stats(x):
    power = (x * x).mean(0)
    lag = correlate(x[:, 1], x[:, 0], mode="full", method="fft")
    peak = np.argmax(lag[len(x) - 25 : len(x) + 24]) - 24 if power.min() > 1e-12 else 0
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x))[:, None], axis=0)) ** 2
    freq = np.fft.rfftfreq(len(x), 1 / RATE)
    bands = np.bincount(
        np.searchsorted([125, 250, 500, 1000, 2000, 4000, 8000], freq), weights=spectrum.sum(1)
    )
    return [
        db(power.mean()),
        db(power[1]) - db(power[0]),
        peak / 24.0,
        *db(bands / (bands.sum() + 1e-12)),
    ]


def candidates(table, first, end):
    events = [(t, s) for t in range(first, end) for s in table.get(t, ()) if s.kind in ("shot", "step")]
    shots = np.asarray([t for t, s in events if s.kind == "shot"])
    steps = np.asarray([t for t, s in events if s.kind == "step"])
    for t, s in events:
        if t < first + 16 or t + 12 >= end:
            continue
        if s.kind == "shot":
            if ((shots > t - 17) & (shots < t + 4)).sum() != 1:
                continue
        elif (np.abs(steps - t) <= 5).sum() != 1 or ((shots >= t - 18) & (shots <= t + 8)).any():
            continue
        yield t, s


def poses(parser, first, last):
    data = parser.parse_ticks(FIELDS)
    result = {}
    for sid, part in data.groupby("steamid"):
        buf = np.zeros((last - first + 1, 9), np.float32)
        part = part[(part.tick >= first) & (part.tick <= last)]
        buf[part.tick.to_numpy() - first] = part[FIELDS].to_numpy(dtype=np.float32)
        buf[~np.isfinite(buf).all(1)] = 0
        result[int(sid)] = buf
    return result


def compare(clips, rounds, occlusion, example, offset, ambient, *, capture=None):
    name, key = clips[0]["map"], clips[0]["demo"]
    if version():
        from .sound_fit import params
        if key in params(version())[2]:
            raise ValueError("learned filter attempted to score its training demo")
    parser = DemoParser("/ds/demos/" + key + ".dem")
    anchors = parse(parser)
    landings = {}
    enhanced = parse(parser, enriched=True, landings=landings)
    table = anchors if mode()=="legacy" else enhanced
    has_steps = any(s.kind == "step" for sounds in table.values() for s in sounds)
    rounds = sorted({r["round"] for r in clips})[:rounds]
    selected = [r for r in clips if r["round"] in rounds]
    first = min(r["freeze"] for r in selected)
    end = max(r["stop"] for r in selected)
    # The final four-tick mix block can include a partial tail. Keep source
    # poses through that block, then truncate the waveform to the recorded POV.
    pos = poses(parser, first, end+3)

    def lookup(t, sid):
        if sid in pos:
            return pos[sid][t - first]

    rows, windows, local, acoustic, mechanical = [], [], [], [], []
    counts = Counter(demos=1, with_steps=int(any(
        s.kind=='step' for row in anchors.values() for s in row)))
    mixes = {}
    for rnd in rounds:
        records = [r for r in selected if r["round"] == rnd and int(r["steamid"]) in pos]
        if not records:
            continue
        begin = records[0]["freeze"]
        truth = {}
        for r in records:
            n = r["stop"] - begin
            if n < 128:
                continue
            pcm = read(r, begin, n)
            if pcm is None:
                counts["skipped_mono_or_short"] += 1
                continue
            truth[int(r["steamid"])] = pcm
        if not truth:
            continue
        seats = len(truth)
        final = max(len(x) // HOP for x in truth.values())
        if seats not in mixes:
            mixes[seats] = Scene(
                name, seats, occlusion=occlusion, ambient=ambient, seed=int(key[:8], 16)
            )
        scene = mixes[seats]
        scene.reset()
        ids = {who: i for i, who in enumerate(truth)}
        stop = np.asarray([len(x) // HOP for x in truth.values()])
        # Exact source poses at the recorded event. Listener updates are at 16 Hz.
        simulation = np.empty((seats, (final + 3) // 4, 2, 1500), "f")
        record = {}
        prev = np.zeros(seats, bool)
        stride = Strides(len(pos))
        preceding = None
        for k in range(len(simulation[0])):
            t = begin + 4 * k
            listener = np.stack([lookup(t, who) for who in truth])
            live = (listener[:, 7] > 0) & (4 * k < stop)
            src = scene.at(table, t, lookup, ids)
            # Estimate missing step packets for the mix only. Comparisons below
            # are always anchored to observed events, never to inferred strides.
            if not has_steps:
                now = np.stack([lookup(t, who) for who in pos])
                if preceding is not None:
                    due = stride.advance(preceding, now, np.zeros(len(pos), bool))
                    for j in due:
                        who = list(pos)[j]
                        src.append(
                            create_source(
                                Source("step", who, variant=t + j), now[j], ids.get(who, -1), 0
                            )
                        )
                    counts["fallback_steps"] += len(due)
                preceding = now
            simulation[:, k] = scene.render(listener, src, live, ~prev)
            for u,source in enumerate(src):
                if source.kind in ("shot","step","land","jump"):
                    when=t+source.offset//HOP
                    record[when,source.xyz[:2],source.kind=="shot"] = (scene.last_block[:,u],scene.room.copy())
            prev = live
        samples = simulation.transpose(0, 1, 3, 2).reshape(seats, -1, 2)
        if not np.isfinite(samples).all():
            raise ValueError("nonfinite simulated audio")
        counts.update(rounds=1, stereo=seats, events=scene.emitted)
        chosen = list(candidates(anchors, begin, begin + final))
        by_actor = {}
        for tick in range(begin, begin+final):
            for src in enhanced.get(tick,()):
                if src.kind in ("clipin","clipout","bolt","draw","zoom","jump"):
                    by_actor.setdefault(src.who,[]).append((tick,src))
            for src in landings.get(tick,()):
                by_actor.setdefault(src.who,[]).append((tick,src))
        for sid, ref in truth.items():
            n = len(ref) // HOP
            hyp = samples[ids[sid], : len(ref)]
            # Real capture has a fixed offset estimated on train matches only.
            a, b = ref[offset * HOP :], hyp[: len(ref) - offset * HOP]
            m = len(b) // 1500
            e = [db(np.mean(z[: m * 1500].reshape(m, 1500, 2) ** 2, axis=(1, 2))) for z in (a, b)]
            windows.append(np.stack(e, 1))
            for tick, src in by_actor.get(sid,()):
                j = tick-begin
                if j>=4 and j+12<n:
                    levels = [db(np.mean(x[j*HOP:(j+8)*HOP]**2)) for x in (a,b)]
                    mechanical.append((src.kind, src.gun, *levels))
            for t, s in chosen:
                j = t - begin
                if j + 12 >= n:
                    continue
                listener, source = lookup(t, sid), lookup(t, s.who)
                if source is None or min(listener[7], source[7]) <= 0:
                    continue
                q = source[:3] - listener[:3]
                q[2] += (60 if s.kind == "shot" else 20) - (64 - 18 * listener[5])
                dist = np.linalg.norm(q)
                angle = np.deg2rad(listener[3])
                pan = (q[0] * np.sin(angle) - q[1] * np.cos(angle)) / max(np.linalg.norm(q[:2]), 0.001)
                if sid == s.who:
                    if s.kind == "shot":
                        local.append(
                            [
                                db(
                                    (x[(j - 5) * HOP : (j + 10) * HOP].reshape(15, HOP, 2) ** 2).mean(
                                        (1, 2)
                                    )
                                )
                                for x in (ref, hyp)
                            ]
                        )
                    continue
                if dist > (2800 if s.kind == "shot" else 1100):
                    continue
                pre = db((ref[(j - 4) * HOP : j * HOP] ** 2).mean())
                one, two = [stats(x[j * HOP : (j + 4) * HOP]) for x in (a, b)]
                geometry = record.get((t, tuple(source[:2]), s.kind=="shot"))
                env=[v[ids[sid]] for v in geometry] if geometry is not None else [np.nan]*2
                front=(q[0]*np.cos(angle)+q[1]*np.sin(angle))/max(np.linalg.norm(q[:2]),.001)
                acoustic.append([*env,front,q[2],int(source[6]!=listener[6])])
                rows.append([int(s.kind == "shot"), s.gun, pan, dist, one[0] - pre, *one, *two])
                if capture is not None:
                    section = slice(j*HOP-100,(j+4)*HOP)
                    capture(b[section].T,a[section].T,rows[-1],front)
                if (
                    example
                    and name == "de_dust2"
                    and j > 256
                    and n - j > 384
                    and s.kind == "shot"
                    and abs(pan) > 0.5
                    and one[0] - pre >= 6
                ):
                    for tag, x in [("recorded", a), ("simulated", b)]:
                        pcm16(
                            DEST / (example + "-" + tag + ".wav"), x[(j - 256) * HOP : (j + 384) * HOP]
                        )
                    print("listen", key, rnd, ids[sid], t, flush=True)
                    example = None
    print(name, key[:8], dict(counts), len(rows), "remote events", flush=True)
    return rows, windows, local, counts, acoustic, mechanical


def summarize(rows, windows, local, counts):
    x = np.asarray(rows)
    power = np.concatenate(windows)
    curve = np.median(np.asarray(local), axis=0)
    shot, gun, pan, dist, lift = x[:, :5].T
    ref, hyp = np.split(x[:, 5:], 2, axis=1)

    def rank(a, b):
        return float(spearmanr(a, b).statistic) if np.ptp(a) and np.ptp(b) else None

    def pct(a):
        return float(np.mean(a) * 100)

    out = dict(
        counts,
        local_shots=len(local),
        windows=len(power),
        seconds=len(power) / 16,
        onset_ticks=(np.diff(curve).argmax(1) + 1 - 5).tolist(),
        envelope_rank=rank(*power.T),
        window_mae_db=float(np.abs(power[:,0]-power[:,1]).mean()),
        energy_dbfs=np.percentile(power, [25, 50, 90, 99], axis=0).tolist(),
        active_ref_pct=pct(power[:, 0] > -55),
        active_sim_pct=pct(power[:, 1] > -55),
    )
    for k, name in enumerate(("step", "shot")):
        base = shot == k
        for clear in (False, True):
            subset = base & ((lift >= 6) if clear else True)
            mask = subset & (np.abs(pan) >= 0.5)
            if not mask.any():
                continue
            a, b = ref[mask], hyp[mask]
            sign = np.sign(pan[mask])
            q = dict(
                total=int(subset.sum()),
                lateral=int(mask.sum()),
                ear_agreement=pct(a[:, 1] * b[:, 1] > 0),
                mute=pct(b[:, 0] < -95),
                ild_rank=rank(a[:, 1], b[:, 1]),
                ild_mae_db=float(np.abs(a[:, 1] - b[:, 1]).mean()),
                median_ild_db=[float(np.median(y[:, 1] * sign)) for y in (a, b)],
                median_lead_ms=[float(np.median(-y[:, 2] * sign)) for y in (a, b)],
                lead_mae_ms=float(np.abs(a[:, 2] - b[:, 2]).mean()),
                level_rank=rank(ref[subset, 0], hyp[subset, 0]),
                level_delta_db=float(np.median(hyp[subset, 0] - ref[subset, 0])),
                level_mae_db=float(np.abs(hyp[subset, 0] - ref[subset, 0]).mean()),
                band_mae_db=float(np.mean(np.abs(a[:, 3:].clip(-50) - b[:, 3:].clip(-50)))),
            )
            out[name + ("_clear" if clear else "_all")] = q
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pool", nargs="+", help="pool disjoint completed comparisons with the same mix"
    )
    parser.add_argument("--split", choices=["train", "dev", "test"], default="dev")
    parser.add_argument("--per-map", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--offset", type=int, choices=range(5), default=2)
    parser.add_argument("--no-walls", action="store_true")
    parser.add_argument("--no-ambient", action="store_true")
    parser.add_argument("--skip", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--name", default="compare")
    parser.add_argument("--maps", nargs="+", choices=MAPS, default=MAPS)
    args = parser.parse_args()
    if not args.name.replace("-", "_").isidentifier():
        parser.error("invalid output name")
    args.mix = mode()
    args.hrtf = os.getenv('M7_HRTF','kemar')
    args.audio = profile()
    rows, windows, local, total = [], [], [], Counter()
    if args.pool:
        seen = set()
        for name in args.pool:
            if not name.replace("-", "_").isidentifier() or name == args.name:
                parser.error("invalid source")
            report = json.loads((DEST / (name + ".json")).read_text())
            settings = report["settings"]
            if settings.get("mix","legacy") != args.mix or settings.get("hrtf","kemar")!=args.hrtf:
                parser.error("different sound profiles")
            if any(
                settings[k] != getattr(args, k) for k in ("split", "offset", "no_walls", "no_ambient")
            ):
                parser.error("incompatible mix or split")
            for record in inventory(settings["split"], settings["per_map"], settings["skip"]):
                key = record[0]["demo"]
                if key in seen:
                    parser.error("overlapping comparison demos")
                seen.add(key)
            for k in ("demos", "rounds", "stereo", "events", "skipped_mono_or_short", "fallback_steps"):
                total[k] += report.get(k, 0)
            with np.load(DEST / (name + ".npz")) as z:
                rows.append(z["events"])
                windows.append(z["windows"])
                local.append(z["local"])
        result = summarize(np.concatenate(rows), windows, np.concatenate(local), total)
        report = json.dumps(dict(sources=args.pool, **result), indent=2, allow_nan=False)
        (DEST / (args.name + ".json")).write_text(report)
        print(report)
        return
    example = args.name
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = []
        for records in inventory(args.split, args.per_map, args.skip):
            if records[0]["map"] not in args.maps:
                continue
            jobs.append(
                pool.submit(
                    compare,
                    records,
                    args.rounds,
                    not args.no_walls,
                    example,
                    args.offset,
                    not args.no_ambient,
                )
            )
            if records[0]["map"] == "de_dust2":
                example = None
        acoustic,mechanical=[],[]
        for job in jobs:
            a, b, c, d, g, mech = job.result()
            acoustic.extend(g)
            mechanical.extend(mech)
            rows.extend(a)
            windows.extend(b)
            local.extend(c)
            total.update(d)
    result = dict(
        settings=vars(args),
        seconds_elapsed=time.monotonic() - start,
        **summarize(rows, windows, local, total)
    )
    result["mechanical"]={}
    for tag in sorted({r[0] for r in mechanical}):
        z=np.array([r[2:] for r in mechanical if r[0]==tag])
        result["mechanical"][tag]=dict(n=len(z), median_db=np.median(z,axis=0).tolist(),
                                       mae=float(np.abs(z[:,0]-z[:,1]).mean()))
    np.savez_compressed(
        DEST / (args.name + ".npz"), events=rows, windows=np.concatenate(windows), local=local,
        acoustic=acoustic, demos=[r[0]["demo"] for r in inventory(args.split,args.per_map,args.skip)
                                   if r[0]["map"] in args.maps]
    )
    report = json.dumps(result, indent=2, allow_nan=False)
    (DEST / (args.name + ".json")).write_text(report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
