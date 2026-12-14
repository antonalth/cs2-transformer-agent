"""Build a read-only recording inventory and deterministic roster-grouped partitions."""
import argparse
import csv
import hashlib
import json
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def connect(root, demo):
    return sqlite3.connect((root / "db" / f"{demo}.db").resolve().as_uri() + "?mode=ro", uri=True)


def partition(manifest, groups):
    train, test = map(set, (manifest["train"], manifest["val"]))
    if train & test or len(train | test) != sum(len(manifest[k]) for k in ("train", "val")):
        raise ValueError("duplicate demo ID")
    reserved = {groups[d] for d in test}
    eligible = sorted({groups[d] for d in train} - reserved,
                      key=lambda key: digest(("model6-v1:" + key).encode()))
    dev = set(eligible[:max(1, round(len(eligible) / 10))])
    return {d: "test" if d in test else "quarantine" if g in reserved
            else "dev" if g in dev else "train" for d, g in groups.items()}


def build(root, out, reviews=None):
    raw = (root / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    excluded = set()
    if reviews:
        with reviews.open() as f:
            excluded = {r["case_key"].split("|")[-1] for r in csv.DictReader(f)
                        if r["status"] == "not_ok"}
    out.mkdir(exist_ok=True, parents=True)
    records, groups, maps = [], {}, {}
    skipped = Counter()
    fingerprints = defaultdict(list)
    for demo in sorted(manifest["train"] + manifest["val"]):
        if not re.fullmatch("[0-9a-f]{32}", demo):
            raise ValueError(demo)
        with (root / "demos" / f"{demo}.dem").open("rb") as f:
            header = f.read(512)
        match = re.search(rb'\x2a([\x04-\x20])(de_[a-z0-9_]+)\x32', header)
        if not match or len(match[2]) != match[1][0]:
            raise ValueError(f"unrecognized map header {demo}")
        maps[demo] = match[2].decode()
        with closing(connect(root, demo)) as db:
            rounds = {r[0]: r[1:] for r in db.execute(
                "SELECT round,starttick,freezetime_endtick,endtick,t_team,ct_team FROM rounds ORDER BY round")}
            rosters = {rnd: dict(db.execute("SELECT playername,steamid FROM player WHERE tick=?", (r[0],)))
                       for rnd, r in rounds.items()}
            complete = Counter(tuple(sorted(ids.values())) for ids in rosters.values()
                               if len(set(ids.values())) == len(ids) == 10)
            if not complete:
                raise ValueError(f"no complete roster {demo}")
            roster = complete.most_common(1)[0][0]
            groups[demo] = digest(json.dumps(roster).encode())
            fingerprints[digest(json.dumps([maps[demo], rounds]).encode())].append(demo)
            for rnd, start, stop, side, name, recorded, path in db.execute(
                    "SELECT * FROM recording ORDER BY roundnumber,team,playername"):
                base, freeze, end, t, ct = rounds[rnd]
                ids = rosters[rnd]
                deaths = dict(json.loads(t if side == "T" else ct))
                filename = Path((path or "").replace("\\", "/")).name
                rel = f"recordings/{demo}/{filename}"
                video = root / rel
                clean = re.sub("[^a-zA-Z0-9_-]", "", name.replace(" ", "_"))
                if not recorded or name not in deaths or base != start or name not in ids or tuple(sorted(ids.values())) != roster:
                    skipped["identity"] += 1
                elif filename != f"{rnd:02}_{side}_{clean}_{start}_{stop}.mp4":
                    skipped["filename"] += 1
                elif rel in excluded:
                    skipped["review"] += 1
                elif not video.is_file() or not video.with_suffix(".wav").is_file():
                    skipped["missing"] += 1
                else:
                    death = deaths[name]
                    records.append(dict(demo=demo, map=maps[demo], round=rnd, side=side,
                                        player=name, steamid=ids[name], start=start, freeze=freeze,
                                        stop=min(stop, end, death if death >= 0 else stop),
                                        recorded_stop=stop, death=death, video=rel))
    split = partition(manifest, groups)
    duplicates = [v for v in fingerprints.values() if len(v) > 1]
    if duplicates:
        raise ValueError(f"duplicate recording metadata {duplicates}")
    hours = defaultdict(Counter)
    with (out / "recordings.jsonl").open("w") as f:
        for r in records:
            r["split"] = split[r["demo"]]
            hours[r["split"]][r["map"]] += max(0, r["stop"] - (r["freeze"] or r["start"]))
            print(json.dumps(r), file=f)
    summary = dict(manifest_sha256=digest(raw), index_sha256=digest((out/"recordings.jsonl").read_bytes()),
                   demos=Counter(split.values()), rosters=len(set(groups.values())),
                   ignored=skipped, recordings=len(records),
                   active_pov_hours={s: {k: round(v / 230400, 2) for k, v in h.items()}
                                     for s, h in hours.items()})
    (out / "splits.json").write_text(json.dumps(dict(summary=summary, split=split, groups=groups,
                                                     maps=maps), indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--reviews", type=Path)
    build(**vars(p.parse_args()))
