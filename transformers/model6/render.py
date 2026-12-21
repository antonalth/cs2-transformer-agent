"""Pack scene-only inputs and render batches directly to CUDA uint8 tensors."""
import argparse
import ctypes as ct
import os
from pathlib import Path
import time

import numpy as np
import torch

from .replay import SCHEMA, SCOPED_SCHEMA


class Replay:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as z:
            self.schema = int(z["schema"])
            if self.schema not in (SCHEMA, SCOPED_SCHEMA):
                raise ValueError("incompatible replay schema")
            self.map = str(z["map"])
            self.sha = str(z["source_sha256"])
            self.tick, self.round, self.ids = z["tick"], z["round"], z["steamid"]
            self.valid, self.mouse, self.buttons = z["valid"], z["mouse"], z["buttons"]
            self.state = np.concatenate((z["players"].reshape(-1, 90), z["smoke"].reshape(-1, 16),
                                         self.tick[:, None]), axis=1, dtype=np.float32)
        if not np.isfinite(self.state).all() or self.state.shape != (len(self.tick), 107):
            raise ValueError("invalid render state")

    def windows(self, length):
        """Return non-overlapping [first scene, POV slot] windows with continuous context."""
        if length < 1:
            raise ValueError("length must be positive")
        boundaries = (np.diff(self.tick) != 4) | (np.diff(self.round) != 0)
        boundaries |= (self.ids[1:] != self.ids[:-1]).any(1)
        result = []
        for slot in range(10):
            ok = self.valid[:, slot].all(1)
            starts = np.flatnonzero(ok & np.r_[True, boundaries | ~ok[:-1]])
            stops = np.flatnonzero(ok & np.r_[boundaries | ~ok[1:], True]) + 1
            for a, b in zip(starts, stops, strict=True):
                result.extend((i, slot) for i in range(a, b-length+1, length))
        return np.asarray(result, dtype=np.int64).reshape(-1, 2)

    def pack(self, rows, slots):
        if np.any((slots < 0) | (slots >= 10)) or np.any((rows < 0) | (rows >= len(self.tick))):
            raise IndexError("invalid scene or POV")
        if not self.valid[rows, slots, 0].all():
            raise ValueError("ineligible POV")
        return torch.from_numpy(np.concatenate((self.state[rows], slots[..., None]),
                                               axis=-1, dtype=np.float32))


BACKENDS = ("native", "cuda", "optix")


class Renderer:
    """One active CUDA stream and map per process. Use as a context manager."""
    def __init__(self, library, asset, expected_map, capacity, width=320, height=240, backend="native"):
        self.backend = BACKENDS.index(backend)
        if not (0 < capacity <= 4096 and 0 < width <= 1920 and width*3 == height*4):
            raise ValueError("expected positive capacity and 4:3 resolution")
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.stream = torch.cuda.current_stream()
        self.width, self.height = width, height
        self.lib = lib = ct.CDLL(str(Path(library).resolve()))
        self.viewmodel = hasattr(lib, "m6_render_viewmodel")
        if os.getenv('M6_REPLAY') == 'scoped-v5' and (
                not self.viewmodel or not hasattr(lib, 'm6_scope_levels') or lib.m6_scope_levels() != 2):
            raise RuntimeError('scoped replay requires the two-level renderer')
        if self.viewmodel:
            lib.m6_set_viewmodel.argtypes = [ct.c_int]
            lib.m6_set_viewmodel.restype = None
            lib.m6_set_viewmodel(1)
        ptr = ct.c_void_p
        lib.m6_open_v2.argtypes = [ct.c_char_p, ct.c_char_p, ct.POINTER(ptr), ct.c_int]
        lib.m6_optix.argtypes = [ptr, ct.c_char_p]
        lib.m6_close.argtypes = [ptr]
        lib.m6_close.restype = None
        lib.m6_render_v2.argtypes = [ptr]*4 + [ct.c_int]*4 + [ptr]
        lib.cs2_map_last_error.restype = ct.c_char_p
        self.env = torch.empty((capacity, lib.m6_state_bytes()), device=self.device, dtype=torch.uint8)
        self.handle = ptr()
        self.standalone = not Path(asset).with_name("cs2_models.cs2mdl").is_file()
        rc = lib.m6_open_v2(str(asset).encode(), expected_map.encode(), ct.byref(self.handle),
                            int(self.standalone))
        if rc:
            raise RuntimeError(f"map load failed {rc}, expected {expected_map}, {lib.cs2_map_last_error()}")

        if backend == "optix":
            ir = Path(library).resolve().with_name("optix_device.optixir")
            rc = lib.m6_optix(self.handle, str(ir).encode())
            if rc:
                lib.m6_close(self.handle)
                raise RuntimeError(f"OptiX initialization failed {rc} with {ir}")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        try:
            self.stream.synchronize()
        finally:
            with torch.cuda.device(self.device):
                self.lib.m6_close(self.handle)
                self.handle = None

    def __call__(self, batch, *, sequence=1, items=None, style=None):
        if self.handle is None or torch.cuda.current_stream() != self.stream:
            raise RuntimeError("renderer closed or called on the wrong stream")
        if (batch.ndim != 2 or batch.shape[1] != 108 or batch.dtype != torch.float32
                or batch.device != self.device or not batch.is_contiguous()
                or not 0 < len(batch) <= len(self.env)):
            raise ValueError("expected a contiguous [N,108] float32 CUDA scene batch within capacity")
        batch.record_stream(self.stream)
        rgb = torch.empty((len(batch), self.height, self.width, 3), device=self.device, dtype=torch.uint8)
        render = self.lib.m6_render_v2
        args = ()
        if sequence != 1 or items is not None:
            if not isinstance(sequence, int) or sequence < 1 or len(batch)%sequence:
                raise ValueError('expected complete sequences of equal length')
            render = self.lib.m6_render_sequence
            render.argtypes = self.lib.m6_render_v2.argtypes + [ct.c_int]
            args = (sequence,)
            if items is not None:
                width = 14 if self.viewmodel else 10
                if (items.shape != (len(batch), width) or items.dtype != torch.int32
                        or items.device != self.device or not items.is_contiguous()):
                    raise ValueError(f'expected contiguous int32 [N,{width}] render metadata on renderer device')
                if self.viewmodel and style is not None:
                    if style.shape != (len(batch), 8) or style.device != self.device:
                        raise ValueError('expected per-row appearance on renderer device')
                    # Hide only the first-person model for foreground dropout. Keep scope FOV intact.
                    slot = batch[:, 107:108].long().clamp(0, 9)
                    hide = (style[:, 7:8] == 0) & (items[:, 10:11] == 0)
                    value = torch.where(hide, -1, items.gather(1, slot))
                    items = items.scatter(1, slot, value)
                items.record_stream(self.stream)
                render = self.lib.m6_render_viewmodel if self.viewmodel else self.lib.m6_render_items
                render.argtypes = self.lib.m6_render_sequence.argtypes + [ct.c_void_p]
                args += (items.data_ptr(),)
        rc = render(self.handle, batch.data_ptr(), self.env.data_ptr(), rgb.data_ptr(),
                    len(batch), self.width, self.height, self.backend, self.stream.cuda_stream, *args)
        if rc:
            raise RuntimeError(f"cs2_render_batch_gpu failed with {rc}")
        return rgb


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("asset", type=Path)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--backend", choices=BACKENDS, default="native")
    args = p.parse_args()
    demo = Replay(args.scene)
    rows, slots = np.nonzero(demo.valid.all(-1))
    with Renderer(args.library, args.asset, demo.map, args.batch, backend=args.backend) as render:
        inputs = demo.pack(rows[:args.batch], slots[:args.batch]).cuda()
        ref = render(inputs)
        if not torch.equal(ref, render(inputs)) or ref.max() == ref.min():
            raise RuntimeError("non-deterministic or blank render")
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(100):
            render(inputs)
        torch.cuda.synchronize()
        print(f"fixed batch, render only: {100*len(inputs)/(time.perf_counter()-start):.1f} POV frames/s")
