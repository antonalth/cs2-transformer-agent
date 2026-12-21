"""An uncut replay of two matched offline trials with the actual 64 Hz camera changes."""
import hashlib
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

from .handover_video import text
from .rl_video import AMBER, BG, CYAN, GREY, LINE, WHITE, timer, writer


def inputs(name, n):
    folder = Path('/out/video')/name
    info = json.loads((folder/'capture.json').read_text())
    with np.load(Path('/out/persistent')/name/f"{info['seed']}.npz") as z:
        pose, rec, moves = z['positions'][:, 0], z['records'][:, 0], z['camera'][:, 0]
        area = z['new_areas'][:, 0]
    with np.load(folder/'trace.npz') as z:
        np.testing.assert_array_equal(moves, z['actions'][:, 0, :, :2])
        np.testing.assert_array_equal(rec, z['records'][:, 0])
    checksum = hashlib.sha256()
    shots = []
    with av.open(str(folder/'views.mkv')) as movie:
        for i, frame in enumerate(movie.decode(video=0)):
            rgb = np.ascontiguousarray(frame.to_ndarray(format='rgb24'))
            checksum.update(rgb)
            if i < n:
                shots.append(Image.fromarray(rgb[:, :320]))
    if checksum.hexdigest() != info['rgb_sha256']:
        raise ValueError('capture checksum mismatch')
    v = moves.reshape(-1, 2)
    changes = np.linalg.norm(np.diff(v, axis=0, prepend=v[:1]), axis=-1)
    valid = (np.arange(4)[None] < rec[:, 5:6]).ravel()
    changes[~valid] = 0.
    changes[4::4][rec[:-1, 4] > 0] = 0.
    return info, pose, shots, rec, area, np.pad(changes, (192, 0))


def compare(before, after, labels=('Previous policy', 'Updated policy')):
    frames = 480
    inputs_a, inputs_b = inputs(before, frames), inputs(after, frames)
    for k in ('solo', 'seed', 'level', 'simulator_hash', 'players', 'worlds', 'cameras'):
        if inputs_a[0][k] != inputs_b[0][k]:
            raise ValueError('incompatible capture')
    if not inputs_a[0]['solo'] or inputs_a[0]['cameras'][0] != 0:
        raise ValueError('expected first solo world')
    np.testing.assert_array_equal(inputs_a[1][0], inputs_b[1][0])
    output = Path('/out/video')/after/'dust2_movement.mp4'
    with writer(output, (1280, 720), crf=19) as show:
        for t in range(frames):
            image = Image.new('RGB', (1280, 720), BG)
            d = ImageDraw.Draw(image)
            text(d, 24, 32, 'Dust II   /   Movement comparison', 24, WHITE, True)
            text(d, 1256, 32, f"Solo FFA    ·    {inputs_a[0]['level'].title()}    ·    1×       {timer(t/16)} / 00:30",
                 18, GREY, True, 'rm')
            d.line((0, 62, 1280, 62), LINE, 2)
            for x, name, color, (_, _, shots, rec, area, delta) in (
                    (0, labels[0], AMBER, inputs_a), (640, labels[1], CYAN, inputs_b)):
                text(d, x+24, 90, name, 21, color, True)
                kills, deaths = rec[:t, 3:5].sum(0).astype(int)
                text(d, x+616, 90, f'{int(area[:t].sum())} new cells     ·     {kills} K    {deaths} D',
                     17, WHITE, True, 'rm')
                image.paste(shots[t].resize((640, 480), Image.Resampling.BICUBIC), (x, 118))
                text(d, x+24, 620, 'Camera velocity change', 16, GREY, True)
                text(d, x+616, 620, 'Last 3 seconds', 15, GREY, False, 'rm')
                for i, a in enumerate(delta[4*t:4*t+192]):
                    u = x+30+3*i
                    d.line((u, 682, u, 682-int(min(float(a), 16)*2.8)), color, 2)
                for i in range(x+26, x+612, 10):
                    d.line((i, 665, i+4, 665), GREY)
            d.line((639, 62, 639, 685), LINE, 2)
            text(d, 640, 701, 'Dashed line marks the 99.9th percentile of camera changes in human demos.',
                 14, GREY, False, 'mm')
            show(image)
    with av.open(str(output)) as clip:
        if sum(1 for _ in clip.decode(video=0)) != frames or clip.streams.video[0].average_rate != 16:
            raise ValueError('incorrect movie length')
    print(output, output.stat().st_size, 'bytes', frames/16, 's')
