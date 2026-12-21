"""Profile optional rendering effects on paired local frames, without touching live arena state."""
import argparse
import ctypes as ct
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .benchmark import report
from .mixed import Video
from .render import Renderer
from .student_data import encoder, remove_opponents


class Settings(ct.Structure):
    """cs2.c src/renderer/raytracer.h, CS2RenderConfig, v8."""
    _fields_ = [(name, ct.c_float if fmt == 'f' else ct.c_int) for name, fmt in zip(
        ('width height fov shadows view players depth aa exposure gamma vm_fov x y z custom '
         'lut contact skin glove ssao radius bloom tonemap fog lights continuous cosmetic').split(),
        'iifiiiiiffffffiffiifffiiiii', strict=True)]


def render_fn(renderer, cfg):
    """Use the same scenes unpacked once by m6_render_v2 for every configuration."""
    ptr = ct.c_void_p
    render = renderer.lib.cs2_render_fast_batch_gpu
    render.argtypes = [ptr, ct.c_int, ptr, ct.POINTER(Settings), ct.c_int, ptr, ptr, ptr]
    rgb = torch.empty(len(renderer.env), 240, 320, 3, device='cuda', dtype=torch.uint8)
    def draw():
        rc = render(renderer.env.data_ptr(), len(rgb), renderer.handle, ct.byref(cfg),
                    renderer.backend, rgb.data_ptr(), None, renderer.stream.cuda_stream)
        if rc:
            raise RuntimeError(f'render failed with {rc}')
        return rgb
    return draw


def overlay():
    """Create a small generic, self-only status display from POV health and side."""
    # A lookup atlas is built once. The timed compositor reads only the visible POV status.
    digits = ['75557', '26227', '71747', '71717', '55711', '74717', '74757', '71111', '75757', '75717']
    atlas = np.zeros((2, 101, 240, 320, 4), dtype=np.uint8)
    for side, tint in enumerate(((255, 202, 102), (143, 209, 250))):
        x = atlas[side]
        x[:, :29, 80:240] = [12, 16, 24, 115]
        for col in range(10):
            left = 80+col*15+10*(col >= 5)
            x[:, 2:14, left:left+12] = [*(tint if col < 5 else (165, 165, 165)), 130]
            x[:, 16:19, left:left+12] = [205, 211, 221, 100]
        x[:, 222:239, 0:114] = [10, 15, 23, 140]
        x[:, 222:239, 204:258] = [10, 15, 23, 140]
        x[:, 119, 158:163] = x[:, 117:122, 160] = [98, 229, 154, 210]
        for health in range(101):
            x[health, 236:238, 80:80+health//4] = [*tint, 235]
            for i, c in enumerate(str(health).rjust(3)):
                if c == ' ':
                    continue
                for r, line in enumerate(digits[int(c)]):
                    for j in range(3):
                        if int(line) & (4 >> j):
                            x[health, 224+2*r:226+2*r, 81+i*8+j*2:83+i*8+j*2] = [*tint, 255]
    atlas = torch.from_numpy(atlas).cuda()
    # Both attribution and timing use the same packed state layout as the renderer.
    from .hud import composite
    def apply(rgb, state):
        if (state.shape != (len(rgb), 108) or not state.is_contiguous() or not rgb.is_contiguous()
                or rgb.shape[1:] != (240, 320, 3) or state.dtype != torch.float32 or rgb.dtype != torch.uint8
                or state.device != atlas.device or rgb.device != atlas.device):
            raise ValueError('incompatible display buffers')
        out = torch.empty_like(rgb)
        composite[(len(state), 150)](rgb, state, atlas, out)
        return out
    return apply


@torch.inference_mode()
def run(args):
    from .horizon import timed
    video = Video(args.work/'paired_dust/dev')
    n = 64
    state = torch.tensor(video.states[::2, 24], device='cuda').contiguous()
    real = torch.tensor(video.rgb[::2, 24], device='cuda')
    assert len(state) == n
    vision = encoder(args.vision)
    def features(rgb):
        return F.normalize(vision(rgb).float().flatten(1), dim=-1)
    target = features(real)
    hud = overlay()
    with Renderer(args.work/'build/libm6render.so', args.asset, 'de_dust2', n, backend='optix') as r:
        bg = r(remove_opponents(state))
        base = r(state)
        visible = (base != bg).any(-1).sum((1, 2))
        sample = visible.topk(6).indices
        views = [real[sample], base[sample]]
        styles = dict(base={}, foreground=dict(view=1), display=dict(view=1),
                      light=dict(view=1, gamma=2.4, contact=.45, lut=1.),
                      post=dict(view=1, ssao=.3, bloom=1., tonemap=1, fog=1, lights=1),
                      shadows=dict(view=1, shadows=1), aa=dict(view=1, aa=2))
        for name, options in styles.items():
            cfg = Settings(width=320, height=240, fov=90, players=1)
            for k, v in options.items():
                setattr(cfg, k, v)
            draw = render_fn(r, cfg)
            def observation():
                rgb = draw()
                return hud(rgb, state) if name not in ('base', 'foreground') else rgb
            for _ in range(5):
                rgb = observation()
            if name == 'base':
                torch.testing.assert_close(rgb, base)
            if name in ('display', 'light', 'post'):
                views.append(rgb[sample])
            reference = features(rgb)
            ms = timed(observation, 120)*1000
            combined = timed(lambda: vision(observation()), 32)*1000
            report(stage='render', name=name, standalone=r.standalone, ms=ms, fps=n*1000/ms,
                   encoder_fps=n*1000/combined, cosine=(reference*target).sum(-1).mean().item(),
                   change=(rgb != base).any(-1).float().mean().item(),
                   rgb_mae=(rgb.float()-real).abs().mean().item())
        path = args.work/'student/fidelity.rgb'
        torch.cat(views, 2).flatten(0, 1).cpu().numpy().tofile(path)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('work', 'vision', 'asset'):
        p.add_argument(key, type=Path)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(p.parse_args())
