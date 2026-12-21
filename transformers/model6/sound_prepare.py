"""Restore surface names lost by the five-class physics bake via triangle centroids."""

import json
from pathlib import Path
import struct
import numpy as np
from scipy.spatial import cKDTree

from .sound_map import Geometry

MAPS = ["de_dust2", "de_ancient", "de_inferno", "de_mirage", "de_nuke", "de_overpass", "de_anubis"]


def bake(name):
    folder = Path("/assets") if name == "de_dust2" else Path("/seven/maps") / name
    path = folder / "world_physics_physics.glb"
    with path.open("rb") as f:
        magic, version, _, length, kind = struct.unpack("<4sIII4s", f.read(20))
        if (magic, version, kind) != (b"glTF", 2, b"JSON"):
            raise ValueError("bad physics export")
        doc = json.loads(f.read(length))
        offset = f.tell() + 8
    raw = np.memmap(path, mode="r", dtype="u1")

    def array(i):
        a = doc["accessors"][i]
        buf = doc["bufferViews"][a["bufferView"]]
        dtype = np.dtype({5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]])
        dim = {"SCALAR": 1, "VEC3": 3}[a["type"]]
        start = offset + buf.get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.ndarray(
            (a["count"], dim),
            dtype,
            raw,
            start,
            (buf.get("byteStride", dim * dtype.itemsize), dtype.itemsize),
        )

    src, labels = [], []
    classes = ["concrete", "wood", "metal", "glass", "clip"]
    for node in doc["nodes"]:
        if "mesh" not in node:
            continue
        surface = node.get("extras", {}).get("SurfaceProperty", "default").lower()
        if surface not in classes:
            classes.append(surface)
        for part in doc["meshes"][node["mesh"]]["primitives"]:
            if part.get("mode", 4) != 4:
                continue
            points = array(part["attributes"]["POSITION"])
            if "indices" in part:
                points = points[array(part["indices"]).ravel()]
            ctr = points.reshape(-1, 3, 3).mean(axis=1)
            src.append(ctr)
            labels.append(np.full(len(ctr), classes.index(surface), np.int16))
    geo = Geometry(name)
    x = geo.tris
    center = x[:, :3] + (x[:, 4:7] + x[:, 8:11]) / 3.0
    d, i = cKDTree(np.concatenate(src)).query(center, distance_upper_bound=0.015, workers=4)
    hit = np.isfinite(d)
    if hit.mean() < 0.95:
        raise ValueError(f"export mismatch {name} {hit.mean()}")
    ids = x[:, 3].view("<u4").astype(np.int16)
    ids[hit] = np.concatenate(labels)[i[hit]]
    print(name, len(ids), "matched", hit.mean(), "materials", len(np.unique(ids)), flush=True)
    out = Path("/reports") / (name + "_surfaces.npz")
    np.savez_compressed(out.with_suffix(".tmp.npz"), names=classes, ids=ids)
    out.with_suffix(".tmp.npz").replace(out)


if __name__ == "__main__":
    for name in MAPS:
        bake(name)
