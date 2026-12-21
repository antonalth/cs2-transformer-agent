"""Compare paired held-out recordings, unmodified renders and the new observation."""

import hashlib
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from .benchmark import report
from .horizon import timed
from .mixed import Video
from .pov_display import Display
from .render import Renderer
from .student_data import encoder


@torch.inference_mode()
def run(args):
    root = args.work
    folder = root / 'pov'
    n = 64
    clips = Video(root / 'paired_dust/dev')
    with np.load(folder / 'dev.npz', allow_pickle=False) as data:
        if (
            data['digest'].item()
            != hashlib.sha256((root / 'paired_dust/dev/clips.json').read_bytes()).hexdigest()
        ):
            raise ValueError('paired demo list changed, rerun pov-data')
        extras = data['status']
    vision = encoder(args.vision)

    def features(rgb):
        return F.normalize(vision(rgb).float().flatten(1), dim=-1)

    def draw(mode):
        rgb = r(states, sequence=seq if mode != 'base' else 1)
        if mode in ('base', 'body'):
            return rgb
        return display(rgb, extra=meta, filtering=mode == 'full')

    for style in ('base', 'pov'):
        build = root / 'build'
        if style == 'pov':
            build = build / 'pov'
        with Renderer(build / 'libm6render.so', args.asset, 'de_dust2', n, backend='optix') as r:
            if style == 'pov':
                display = Display(r, root)
            states = torch.tensor(clips.states[::2, 24], device='cuda').contiguous()
            meta = torch.tensor(extras[::2, 24], device='cuda')
            seq = 1
            modes = ['base'] if style == 'base' else ['body', 'display', 'full']
            for mode in modes:
                for _ in range(6):
                    rgb = draw(mode)
                    vision(rgb)
                raw = [n / timed(lambda: draw(mode), 60) for _ in range(3)]
                total = [n / timed(lambda: vision(draw(mode)), 24) for _ in range(3)]
                report(stage='speed', mode=mode, render=raw, combined=total)
            # Compare every frame of every clip with its real counterpart and a
            # different recording at the same within-clip frame index.
            seq = 64
            totals = {mode: [] for mode in modes}
            other = features(torch.tensor(clips.rgb[-1], device='cuda'))
            for idx in range(len(clips.clips)):
                states = torch.tensor(clips.states[idx], device='cuda').contiguous()
                meta = torch.tensor(extras[idx], device='cuda')
                real = torch.tensor(clips.rgb[idx], device='cuda')
                target = features(real)
                for mode in modes:
                    rgb = draw(mode)
                    feat = features(rgb)
                    mae = (rgb.float() - real).abs().mean(-1)
                    totals[mode].append(
                        torch.stack(
                            [
                                mae.mean(),
                                mae[:, 40:160, 40:280].mean(),
                                (feat * target).sum(-1).mean(),
                                (feat * other).sum(-1).mean(),
                            ]
                        )
                    )
                if idx in args.clips:
                    rgb.cpu().numpy().tofile(folder / f'{style}-clip{idx}.rgb')
                    clips.rgb[idx].tofile(folder / f'real-clip{idx}.rgb')
                other = target
            for mode, scores in totals.items():
                values = torch.stack(scores).mean(0).tolist()
                report(
                    stage='paired',
                    mode=mode,
                    frames=n * len(scores),
                    **dict(zip(['mae', 'center', 'cosine', 'shuffled'], values, strict=True)),
                )
            if style == 'pov':
                # No dependence on adjacent clip rows or later states in a batch.
                reference = draw('full')
                states[32:] = states[:32].clone()
                torch.testing.assert_close(draw('full')[:32], reference[:32], rtol=0, atol=0)
                seq = 32
                check = draw('full')
                seq = 1
                torch.testing.assert_close(check[32], draw('full')[32], rtol=0, atol=0)
                print('causality and sequence reset checks passed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('work', 'vision', 'asset'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--clips', nargs='*', type=int, default=[])
    with torch.cuda.stream(torch.cuda.Stream()):
        run(parser.parse_args())
