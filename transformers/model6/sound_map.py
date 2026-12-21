"""Batched floor and line-of-sight queries against local cs2.c physics assets."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np


@lru_cache(maxsize=1)
def library():
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["bash", "/code/model6/check_engine.sh"], check=True)
        # The two adapter field renames don't change the ABI.
        types = Path("/sim/src/engine/types.h").read_text()
        tag = "#define CS2_MAX_PLAYERS          10"
        if types.count(tag) != 1:
            raise RuntimeError("unrecognized cs2.c layout")
        Path(tmp, "engine").mkdir()
        Path(tmp, "engine/types.h").write_text(types.replace(tag, tag[:-2] + "30"))
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-fPIC",
                "-shared",
                "-I",
                tmp,
                "-I",
                "/sim/src",
                "/code/model6/sound_map.cpp",
                "-o",
                tmp + "/map.so",
            ],
            check=True,
        )
        lib = ct.CDLL(tmp + "/map.so")
    p, i = ct.c_void_p, ct.c_int
    lib.sound_map.argtypes = [p, ct.c_size_t, ct.c_char_p, p]
    lib.sound_trace.argtypes = [p, i, p, i, p, p, p, i]
    lib.sound_room.argtypes = [p, i, p, p]
    lib.sound_room.restype = None
    lib.sound_trace.restype = None
    lib.sound_state.argtypes = [p, i, p, p, p]
    return lib


def unpack(states):
    lib = library()
    if states.dtype != np.uint8 or states.shape[-1] != lib.scene_size():
        raise ValueError("incompatible cs2.c 30-seat ABI")
    states = np.ascontiguousarray(states)
    n = states.size // states.shape[-1]
    actors = np.zeros((n, 30, 16), np.float32)
    meta = np.empty((n, 4), np.int32)
    effects = np.zeros((n, 17, 6), np.float32)
    if lib.sound_state(states.ctypes.data, n, actors.ctypes.data, meta.ctypes.data, effects.ctypes.data):
        raise ValueError("invalid roster")
    return actors, meta, effects


class Geometry:
    def __init__(self, name):
        root = Path("/assets") if name == "de_dust2" else Path("/seven/maps") / name
        self.lib = library()
        self.source = np.memmap(root / (name + ".cs2map"), mode="r", dtype="u1")
        offsets = np.zeros(2, dtype=np.uintp)
        if self.lib.sound_map(
            self.source.ctypes.data, len(self.source), name.encode(), offsets.ctypes.data
        ):
            raise ValueError(f"bad map {name}")
        start, n = map(int, offsets)
        self.tris = np.ndarray((n, 16), dtype="<f4", buffer=self.source, offset=start)
        self.material = self.tris[:, 3].view("<u4")
        self.names = np.array(["concrete", "wood", "metal", "glass", "concrete"])
        richer = Path("/reports") / (name + "_surfaces.npz")
        if richer.exists():
            with np.load(richer) as z:
                if z["ids"].shape != (n,):
                    raise ValueError("wrong material map")
                self.names, self.material = z["names"], z["ids"]

    def enclosure(self, ears):
        ears = np.ascontiguousarray(ears, dtype=np.float32)
        if ears.shape != (len(ears), 5):
            raise ValueError("listener shape")
        room = np.empty(len(ears), np.float32)
        self.lib.sound_room(self.source.ctypes.data, len(ears), ears.ctypes.data, room.ctypes.data)
        return room

    def trace(self, ears, source, *, physics=False):
        ears = np.ascontiguousarray(ears, dtype=np.float32)
        source = np.ascontiguousarray(source, dtype=np.float32)
        if ears.shape != (len(ears), 5) or source.shape != (len(source), 3):
            raise ValueError("expected XYZ yaw pitch per listener, XYZ per source")
        blocked = np.zeros((len(ears), len(source)), np.float32)
        floor = np.empty(len(source), np.int32)
        self.lib.sound_trace(
            self.source.ctypes.data,
            len(ears),
            ears.ctypes.data,
            len(source),
            source.ctypes.data,
            floor.ctypes.data,
            blocked.ctypes.data,
            int(physics),
        )
        surface = self.names[self.material[floor]]
        surface[floor < 0] = "concrete"
        return surface, blocked
