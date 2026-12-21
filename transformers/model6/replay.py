"""Parse .dem files once into 16 Hz shared scenes and future 32 Hz BC targets."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import tempfile
import time

import numpy as np

# xyz, yaw, pitch, duck, team, health, airborne. No future-derived fields.
FIELDS = "X Y Z yaw pitch duck_amount team_num health is_airborne".split()
EXTRA = "buttons is_scoped total_rounds_played is_warmup_period is_freeze_period aim_punch_angle".split()
EVENTS = ["round_freeze_end", "round_end", "smokegrenade_detonate", "smokegrenade_expired"]
SCHEMA = 4
SCOPED_SCHEMA = 5
CAMERA_FOV = 'CCSPlayerPawn.CCSPlayer_CameraServices.m_iFOV'


def tick_deltas(angles, punch):
    def change(x):
        return (np.diff(x, axis=1) + 180) % 360 - 180
    return change(punch) - change(angles)


def targets(angles, punch, buttons, alive):
    """[scenes,5 ticks,players,...] -> two slots (t,t+2], (t+2,t+4].
    Match the existing extraction's X right, Y up convention. These are estimates.
    """
    diff = tick_deltas(angles, punch)
    mouse = np.stack((diff[:, 0]+diff[:, 1], diff[:, 2]+diff[:, 3]), axis=2)
    keys = np.stack((buttons[:, 1] | buttons[:, 2], buttons[:, 3] | buttons[:, 4]), axis=2)
    live = np.logical_and.accumulate(alive, axis=1)
    valid = live[:, [2, 4]].transpose(0, 2, 1) & np.isfinite(mouse).all(-1)
    return np.where(valid[..., None], mouse, 0), np.where(valid, keys, 0), valid


def smoke_events(events, ticks, starts):
    # Approximate age using past events only. Skip scenes that exceed the engine limit.
    clouds = np.zeros((len(ticks), 4, 4), np.float32)
    count = np.zeros(len(ticks), np.int32)
    expirations = events.get("smokegrenade_expired")
    if "smokegrenade_detonate" in events:
        for e in events["smokegrenade_detonate"].itertuples():
            stop = e.tick + 23*64
            if expirations is not None and len(expirations):
                end = expirations.tick[(expirations.entityid == e.entityid) & (expirations.tick > e.tick)]
                if len(end):
                    stop = min(stop, int(end.min()))
            rows = np.flatnonzero((ticks >= e.tick) & (ticks < stop) & (starts <= e.tick))
            idx = rows[count[rows] < 4]
            clouds[idx, count[idx], :3] = e.x, e.y, e.z
            clouds[idx, count[idx], 3] = 23 - (ticks[idx] - e.tick) / 64
            count[rows] += 1
    return clouds, count <= 4


def extract(parser, *, native=False, calibrated=False):
    events = dict(parser.parse_events(EVENTS))
    # FACEIT can emit an extra first round and abandoned restarts. Keep the
    # last completed instance of each round and its immediately preceding freeze.
    ends = np.sort(events["round_end"].tick.unique())
    freezes = np.sort(events["round_freeze_end"].tick.unique())
    prior = np.searchsorted(freezes, ends) - 1
    # Several round_end events can follow a single freeze during a rollback.
    # The first closes play. Ignore additional ends until the next freeze.
    paired = (prior >= 0) & (np.diff(prior, prepend=-1) > 0)
    if not paired.any():
        raise ValueError("no complete round boundaries")
    starts, ends = freezes[prior[paired]], ends[paired]
    df = parser.parse_ticks(FIELDS + EXTRA + (['m_zoomLevel', CAMERA_FOV] if calibrated else []))
    df = df.loc[(~df.is_warmup_period) & (~df.is_freeze_period) & df.team_num.isin([2, 3])
                & (df.steamid > 0)].sort_values(["tick", "steamid"])
    # Coaches can have team IDs and a pawn but never spawn as a live player.
    df = df.loc[df.groupby("steamid").health.transform("max") > 0]
    ticks, idx, count = np.unique(df.tick.to_numpy(), return_index=True, return_counts=True)
    rd = np.searchsorted(starts, ticks, side="right") - 1
    active = (rd >= 0) & (ticks < ends[rd])
    pick = np.flatnonzero(active & ((ticks - starts[rd]) % 4 == 0))
    pick = pick[pick + 4 < len(ticks)]
    win = pick[:, None] + np.arange(5)
    ok = ((count[win] == 10) & active[win] & (rd[win] == rd[pick, None])).all(1)
    pick = pick[ok & (ticks[pick+4] == ticks[pick]+4)]
    if not len(pick):
        raise ValueError("no complete five-tick windows")
    rows = idx[pick, None, None] + np.arange(50).reshape(1, 5, 10)
    ids = df.steamid.to_numpy(dtype=np.uint64)[rows]
    unique = (ids[:, 0, 1:] > ids[:, 0, :-1]).all(1)
    good = unique & (ids == ids[:, :1]).all((1, 2))
    team = df.team_num.to_numpy()[rows]
    good &= (team == team[:, :1]).all((1, 2)) & ((team[:, 0] == 2).sum(1) == 5)
    rounds = df.total_rounds_played.to_numpy()[rows]
    good &= (rounds == rounds[:, :1, :1]).all((1, 2))
    # Event round numbers can include a preliminary side-selection round.
    # The per-tick completed-round count resets when the match actually starts.
    for number in np.unique(rounds[:, 0, 0]):
        group = rounds[:, 0, 0] == number
        good[group] &= rd[pick[group]] == rd[pick[group]].max()
    states = df[FIELDS].to_numpy(dtype=np.float32)[rows[:, 0]]
    alive = df.health.to_numpy()[rows] > 0
    good &= (~alive[:, 0] | np.isfinite(states).all(-1)).all(1)
    states[~alive[:, 0]] = 0
    scopes = df.is_scoped.to_numpy(dtype=bool)[rows]
    angles = df[["yaw", "pitch"]].to_numpy(dtype=np.float32)[rows]
    # The parser reports punch as [pitch,yaw,roll].
    punch = np.array([v[:2] if isinstance(v, (list, tuple, np.ndarray)) else (np.nan, np.nan)
                      for v in df.aim_punch_angle], np.float32)[:, ::-1][rows]
    buttons = df.buttons.to_numpy(dtype=np.uint64)[rows]
    mouse, keys, valid = targets(angles, punch, buttons, alive)
    if not calibrated:
        # Preserve the v4 dataset for old checkpoints and the renderer without item metadata.
        valid &= ~scopes[:, 0, :, None]
    clouds, capacity = smoke_events(events, ticks[pick], starts[rd[pick]])
    keep = good & capacity & valid.any((1, 2))
    arrays = dict(tick=ticks[pick], round=rounds[:, 0, 0]+1, steamid=ids[:, 0],
                  players=states, smoke=clouds, mouse=mouse, buttons=keys, valid=valid)
    if calibrated:
        # State at t is the only camera input. Keep the four following ticks for
        # transition audits, never for rendering or deciding the current zoom.
        level = df['m_zoomLevel'].to_numpy(dtype=np.float32, na_value=np.nan)[rows]
        fov = df[CAMERA_FOV].to_numpy(dtype=np.float32, na_value=np.nan)[rows]
        level = np.where(scopes, np.where(np.isin(level, [1, 2]), level, -1), 0)
        arrays.update(zoom=level.transpose(0, 2, 1).astype(np.int8),
                      fov=np.where((fov >= 0) & (fov < 180), fov, -1).transpose(0, 2, 1).astype(np.int16))
    if native:
        arrays.update(delta64=tick_deltas(angles, punch).transpose(0, 2, 1, 3),
                      buttons64=buttons[:, 1:].transpose(0, 2, 1))
    if not keep.any():
        raise ValueError("no eligible POVs")
    return {k: v[keep] for k, v in arrays.items()}


def convert(path, out):
    from demoparser2 import DemoParser

    start = time.monotonic()
    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    parser = DemoParser(str(path))
    header = parser.parse_header()
    cache_key = f"{sha}-v{SCHEMA}-{version('demoparser2')}"
    dest = out / (cache_key + ".npz")
    if not dest.exists():
        arrays = extract(parser)
        with tempfile.NamedTemporaryFile(dir=out, suffix=".npz") as f:
            np.savez(f, **arrays, map=header["map_name"], source_sha256=sha, schema=SCHEMA,
                     patch=header["patch_version"])
            f.flush()
            # Atomic publication on the same filesystem.
            with Path(f.name).open("rb") as check:
                with np.load(check, allow_pickle=False) as data:
                    assert data["tick"].size > 0
            try:
                dest.hardlink_to(f.name)
            except FileExistsError:
                pass
    with np.load(dest, allow_pickle=False) as z:
        result = dict(source=path.name, file=dest.name, map=str(z["map"]), patch=str(z["patch"]),
                      rounds=np.unique(z["round"]).tolist(), scenes=len(z["tick"]),
                      pov_frames=int(z["valid"].all(-1).sum()), bytes=dest.stat().st_size,
                      smoke_frames=int((z["smoke"][:, :, 3] > 0).any(1).sum()),
                      seconds=round(time.monotonic()-start, 3))
    print(json.dumps(result), flush=True)
    return dest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    files = sorted(args.source.glob("*.dem")) if args.source.is_dir() else [args.source]
    if not files:
        p.error("no .dem files")
    failures = 0
    for path in files:
        try:
            convert(path, args.out)
        except Exception as exc:
            failures += 1
            print(json.dumps(dict(source=path.name, error=str(exc))), flush=True)
    if failures:
        raise SystemExit(f"{failures} replay conversions failed")
