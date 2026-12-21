"""One fused GPU pass for the 320x240 training and live observation paths."""

import ctypes as ct

import torch
import triton
import triton.language as tl

from .pov_atlas import deathmatch_display, displays, foregrounds, mesh_foregrounds, numbers


@triton.jit
def _display(
    rgb,
    status,
    extra,
    sprites,
    hud,
    text,
    output,
    style,
    hits,
    LABELS: tl.constexpr,
    REPLAY: tl.constexpr,
    FILTER: tl.constexpr,
    MESH: tl.constexpr,
    RANDOM: tl.constexpr,
    VM: tl.constexpr,
    DEATHMATCH: tl.constexpr,
):
    i = tl.program_id(0)
    block = tl.program_id(1)
    p = block * 512 + tl.arange(0, 512)
    x, y = p % 320, p // 320
    s = status + i * 10
    side = tl.minimum(tl.maximum(tl.load(s), 0), 1)
    left = tl.minimum(tl.maximum(tl.load(s + 2), 0), 5)
    right = tl.minimum(tl.maximum(tl.load(s + 3), 0), 5)
    stat = extra + i * 6 if REPLAY else s + 4
    if MESH:
        family = tl.load(stat + 5)
        item = tl.where((family >= 0) & (family <= 8), family, 0)
    else:
        family = tl.minimum(tl.maximum(tl.load(stat + 5), 0), 3)
        item = tl.where(family == 0, side, family + 1)
    base = (i * 76800 + p) * 3
    r = tl.load(rgb + base).to(tl.float32)
    g = tl.load(rgb + base + 1).to(tl.float32)
    b = tl.load(rgb + base + 2).to(tl.float32)
    luma = (r + 2.0 * g + b) * 0.25
    if block < 6 or block >= 136:
        # Fixed, nonoverlapping 32x12 number sprites at the bottom, timer at the top.
        value = tl.full((512,), -1, tl.int32)
        col = x
        kind = tl.full((512,), 0, tl.int32)
        for k in tl.static_range(6):
            pos = (1, 51, 82, 215, 238, 150)[k]
            if DEATHMATCH:
                pos = (-64, -64, 92, 215, 232, 150)[k]
            visible = (x >= pos) & (x < pos + (32, 22, 25, 22, 22, 20)[k])
            if k == 0:
                v = tl.load(stat + 1)
                v = tl.where(v >= 0, v // 50, -1)
            elif k == 1:
                v = tl.load(stat)
            elif k == 2:
                v = tl.load(s + 1)
            else:
                v = tl.load(stat + k - 1)
            value = tl.where(visible, v, value)
            col = tl.where(visible, x - pos, col)
            kind = tl.where(visible, (2, 0, 3, 0, 0, 1)[k], kind)
        row = tl.where(kind == 1, y + 0, y - 223)
        active = (row >= 0) & (row < 12) & (value >= 0) & (value <= 320) & ((kind != 1) | (row < 9))
        offset = (
            ((side * 4 + kind) * 322 + tl.where(active, value, 321)) * 384
            + tl.minimum(tl.maximum(row, 0), 11) * 32
            + tl.minimum(tl.maximum(col, 0), 31)
        )
        glyph = text + offset * 4
        alpha = tl.load(glyph + 3).to(tl.float32) / 255.0
    else:
        glyph = text + 0 * p
        alpha = tl.full((512,), 0.0, tl.float32)
    h = hud + (((side * 6 + left) * 6 + right) * 76800 + p) * 4
    if DEATHMATCH:
        h = hud + (side * 76800 + p) * 4
    ha = tl.load(h + 3).to(tl.float32) / 255.0
    if VM:
        # Keep the native scope image clear of the HUD's center glyph.
        center = (tl.abs(x - 160) <= 1) & (tl.abs(y - 120) <= 1)
        ha = tl.where(center & ((family == 4) | (family == 8)), 0.0, ha)
    if RANDOM:
        a = style + i * 8
        opacity = tl.load(a + 6)
        ha *= opacity
        alpha *= opacity
    if LABELS:
        # A visible player behind an opaque HUD glyph is not a training target.
        tl.store(hits+i*76800+p, 0, mask=(1.-ha)*(1.-alpha)<.5)
    if not VM:
        if block >= 75:
            src_x, src_y = x, y - 120
            if RANDOM:
                # Anchor to the viewport borders, avoiding a detached sleeve.
                src_x = tl.minimum(
                    319, tl.maximum(0, (x + tl.load(a + 4) * tl.minimum(x, 319 - x) + 0.5).to(tl.int32))
                )
                src_y = tl.minimum(
                    119, tl.maximum(0, (y - 120 + tl.load(a + 5) * (239 - y) + 0.5).to(tl.int32))
                )
            fg = sprites + (item * 38400 + src_y * 320 + src_x) * 4
            fa = tl.load(fg + 3).to(tl.float32) / 255.0
            if RANDOM:
                fa *= tl.load(a + 7)
        else:
            fg = sprites + p * 0
            fa = tl.full((512,), 0.0, tl.float32)
    for c in tl.static_range(3):
        v = (r, g, b)[c]
        if FILTER:
            # Small spatial low-pass to approximate the downsampled recordings.
            shift = tl.where(y == 239, -960, 960)
            dx = tl.where(x == 319, -3, 3)
            avg = tl.load(rgb + base + c + shift).to(tl.float32) + tl.load(rgb + base + c + dx).to(tl.float32)
            v = v * 0.58 + avg * 0.21
            v = v * 1.10 + (v - luma) * 0.23 - 3.0
        if not VM:
            if block >= 75:
                f = tl.load(fg + c).to(tl.float32)
                if RANDOM:
                    f *= tl.load(a + 2) + (1 - c) * tl.load(a + 3)
                v += (f - v) * fa
        if RANDOM:
            v *= tl.load(a) + (1 - c) * tl.load(a + 1)
        v += (tl.load(h + c).to(tl.float32) - v) * ha
        if block < 6 or block >= 136:
            v += (tl.load(glyph + c).to(tl.float32) - v) * alpha
        tl.store(output + base + c, tl.clamp(v + 0.5, 0.0, 255.0))


class Display:
    def __init__(self, renderer, root, mesh=False):
        if (renderer.width, renderer.height) != (320, 240):
            raise ValueError('POV display requires 320x240')
        self.r = renderer
        self.mesh = mesh
        self.dm_hud = None
        self.status = torch.empty((len(renderer.env), 10), device=renderer.device, dtype=torch.int32)
        self.read = renderer.lib.m6_status
        self.read.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p]
        # The native renderer already wrote the first-person pixels. Skip sprite I/O entirely.
        if renderer.viewmodel:
            self.atlas = (
                torch.empty(1, device=renderer.device, dtype=torch.uint8),
                torch.from_numpy(displays()).to(renderer.device),
                torch.from_numpy(numbers()).to(renderer.device),
            )
            return
        self.atlas = tuple(
            torch.from_numpy(x).to(renderer.device)
            for x in (mesh_foregrounds(root) if mesh else foregrounds(root), displays(), numbers())
        )

    def __call__(self, rgb, *, live=False, extra=None, filtering=True, reuse=False, style=None, deathmatch=False, hits=None):
        n = len(rgb)
        r = self.r
        if style is not None and (
            style.shape != (n, 8)
            or style.dtype != torch.float32
            or style.device != r.device
            or not style.is_contiguous()
        ):
            raise ValueError('expected contiguous float32 appearance [N,8] on renderer device')
        if (
            not 0 < n <= len(r.env)
            or not r.handle
            or torch.cuda.current_stream() != r.stream
            or rgb.shape != (n, 240, 320, 3)
            or rgb.dtype != torch.uint8
            or not rgb.is_contiguous()
            or rgb.device != r.device
        ):
            raise ValueError('invalid POV RGB buffer or stream')
        if extra is not None and (
            live
            or extra.shape != (n, 6)
            or extra.device != r.device
            or extra.dtype != torch.int32
            or not extra.is_contiguous()
        ):
            raise ValueError('expected contiguous replay status [N,6] on renderer device')
        if not reuse and self.read(r.env.data_ptr(), self.status.data_ptr(), n, live, r.stream.cuda_stream):
            raise RuntimeError('status read failed')
        out = torch.empty_like(rgb)
        if deathmatch and self.dm_hud is None:
            self.dm_hud = torch.from_numpy(deathmatch_display()).to(r.device)
        sprites, hud, text = self.atlas
        if hits is not None:
            assert hits.shape==(n,240,320) and hits.dtype==torch.int32 and hits.is_contiguous()
        _display[(n, 150)](
            rgb,
            self.status,
            extra if extra is not None else self.status,
            sprites,
            self.dm_hud if deathmatch else hud,
            text,
            out,
            style if style is not None else self.status,
            hits if hits is not None else self.status,
            hits is not None,
            extra is not None,
            filtering,
            self.mesh,
            style is not None,
            r.viewmodel,
            deathmatch,
        )
        return out


def trace_status(display, build, trace, count, length, character=False):
    """Recover missing self status by replaying the original native trace.
    Check exact state parity before using any metadata from the replay.
    """
    from .teacher_loop import StateArena

    env = StateArena(display.r, build / 'libm6sim.so', vary=trace.get('vary', False))
    if len(trace['states']) != env.n * trace['batches'] or count > env.n:
        raise ValueError('expected first batch of the 1024-lane native traces')
    env.reset(trace['seed'], trace['mode'])
    snapshots, status = [], []
    if character:
        read_items = display.r.lib.m6_view_items if display.r.viewmodel else display.r.lib.m6_items
        read_items.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p]
    for _ in range(length):
        snapshots.append(env.observe()[:count].clone())
        env.check(
            display.read(
                display.r.env.data_ptr(), display.status.data_ptr(), count, 1, env.stream.cuda_stream
            )
        )
        hud = display.status[:count, 4:]
        if character:
            items = hud.new_empty((count, 14 if display.r.viewmodel else 10))
            env.check(read_items(display.r.env.data_ptr(), items.data_ptr(), count, env.stream.cuda_stream))
            status.append(torch.cat((hud, items), -1))
        else:
            status.append(hud.clone())
        env.reference(env.idle, 7)
    torch.testing.assert_close(
        torch.stack(snapshots, 1).cpu(), trace['states'][:count, :length], rtol=0, atol=0
    )
    return torch.stack(status, 1)
