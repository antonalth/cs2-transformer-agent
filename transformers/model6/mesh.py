"""Measure the standalone player pack and export paired observations."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from .benchmark import report
from .horizon import timed
from .mixed import Video
from .pov_display import Display
from .random_views import RandomViews
from .render import Renderer
from .student_data import encoder


def verify_viewmodel(renderer, state, items):
    """Same camera, six different viewmodel states. Include an identical idle control."""
    states = state.expand(7, -1).contiguous()
    ids = items.expand(7, -1).clone()
    ids[:, 10:] = -1
    ids[:, 10] = 0
    # The renderer hashes its sampling jitter with the batch index. Compare each lane to itself.
    idle = renderer(states, items=ids)
    ids[1, 11] = 140
    ids[2, 12] = 900
    ids[3, 13] = 600
    ids[4, 10] = 1
    style = torch.ones(7, 8, device=states.device)
    style[5, 7] = 0
    rgb = renderer(states, items=ids, style=style)
    changes = (rgb[1:] != idle[1:]).any(-1).sum((1, 2)).tolist()
    if min(changes[:-1]) < 100 or changes[-1] != 0:
        raise RuntimeError(f'unexpected first-person visual differences {changes}')
    report(viewmodel_changed_pixels=changes)


@torch.inference_mode()
def run(args):
    root = args.work
    profiles = ('mesh', 'character') if args.character else ('pov', 'mesh')
    if args.viewmodel:
        profiles = ('character', 'viewmodel')
    folder = root / profiles[-1]
    folder.mkdir(exist_ok=True)
    clips = Video(root / 'paired_dust/dev')
    vision = encoder(args.vision)
    digest = hashlib.sha256((root / 'paired_dust/dev/clips.json').read_bytes()).hexdigest()
    for profile in profiles:
        mesh = profile != 'pov'
        with np.load(root / profile / 'dev.npz') as data:
            if data['digest'].item() != digest:
                raise ValueError('stale status cache')
            items = (
                torch.tensor(data['items'], device='cuda') if profile in ('character', 'viewmodel') else None
            )
            meta = torch.tensor(data['status'], device='cuda')
        if mesh:
            assert meta[109, 24, 5].item() == 4
        with Renderer(
            root / 'build' / profile / 'libm6render.so', args.asset, 'de_dust2', 64, backend='optix'
        ) as r:
            display = Display(r, root, mesh)
            rng = RandomViews(876, 'cuda')
            states = torch.tensor(clips.states[::2, 24], device='cuda').contiguous()
            extra = meta[::2, 24].contiguous()
            ids = items[::2, 24].contiguous() if items is not None else None
            for randomized in [False, True] if mesh else [False]:

                def render():
                    style = rng.sample(64, 1) if randomized else None
                    return display(r(states, items=ids, style=style), extra=extra, style=style)

                for _ in range(5):
                    vision(render())
                raw = [64 / timed(render, 60) for _ in range(3)]
                total = [64 / timed(lambda: vision(render()), 24) for _ in range(3)]
                report(profile=profile, randomized=randomized, render=raw, combined=total)
            if r.viewmodel:
                verify_viewmodel(r, torch.tensor(clips.states[109, 24], device='cuda'), items[109, 24])
            for idx in args.clips:
                states = torch.tensor(clips.states[idx], device='cuda').contiguous()
                ids = items[idx] if items is not None else None
                rgb = r(states, sequence=64, items=ids)
                result = display(rgb, extra=meta[idx])
                result.cpu().numpy().tofile(folder / f'{profile}-{idx}.rgb')
                if profile == profiles[-1]:
                    clips.rgb[idx].tofile(folder / f'real-{idx}.rgb')
                    print(idx, meta[idx, 24].tolist())
                    variants = rng.sample(64, 1)
                    sample_ids = ids[24:25].expand(64, -1).contiguous() if ids is not None else None
                    repeated = r(states[24:25].expand(64, -1).contiguous(), items=sample_ids, style=variants)
                    sample = display(
                        repeated,
                        extra=meta[idx, 24:25].expand(64, -1).contiguous(),
                        style=variants,
                    )
                    sample.cpu().numpy().tofile(folder / f'variants-{idx}.rgb')
                    style = rng.sample(1, 64)
                    (folder / f"foreground-{idx}.txt").write_text(
                        "visible" if style[0, 7].item() else "hidden"
                    )
                    rgb = r(states, sequence=64, items=ids, style=style)
                    alt = display(rgb, extra=meta[idx], style=style)
                    alt.cpu().numpy().tofile(folder / f'aug-{idx}.rgb')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('work', 'vision', 'asset'):
        p.add_argument(key, type=Path)
    p.add_argument('--viewmodel', action='store_true')
    p.add_argument('--character', action='store_true')
    p.add_argument('--clips', type=int, nargs='+')
    args = p.parse_args()
    if args.clips is None:
        args.clips = [109, 67, 34, 42, 79, 1, 36, 12, 22, 97]
        if args.viewmodel:
            args.clips.extend([0, 2, 44, 80])
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)
