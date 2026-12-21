"""Show two selected human-to-model transitions at the actual policy resolution."""

from functools import lru_cache
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = Path('/out')
BG, INK, MUTE, LINE = '#0c1421', '#f4f7fc', '#b5c5d9', '#35495f'
MINT, GOLD, RED = '#59e2c6', '#ffbd68', '#ff9488'


@lru_cache(maxsize=24)
def face(size, weight):
    return ImageFont.truetype('/fonts/Inter-' + weight + '.otf', size)


def text(d, x, y, s, size=22, color=INK, bold=False, anchor='lm'):
    d.text((x, y), s, font=face(size, 'SemiBold' if bold else 'Medium'), fill=color, anchor=anchor)


def page(title, speed):
    im = Image.new('RGB', (1280, 720), BG)
    d = ImageDraw.Draw(im)
    text(d, 32, 41, title, 28, INK, True)
    text(d, 1248, 41, speed, 19, MUTE, True, 'rm')
    d.line((32, 77, 1248, 77), fill=LINE, width=2)
    return im, d


def compare(i, num, z):
    row = json.loads(str(z['info']))[i]
    with np.load(OUT / f'example-{i}.npz') as data:
        history = data['history']
        clips = {key: (data[key], data[key + '_act'], z['human_' + key][i]) for key in ('cold', 'warm')}
    assert np.array_equal(clips['cold'][0][0], clips['warm'][0][0])
    title = f'Duel {num}   /   Dust II     ·     Round {row["round"]}'
    for j, img in enumerate(history):
        im, d = page(title, 'HUMAN REPLAY     /     1× SPEED')
        im.paste(Image.fromarray(img).resize((736, 552), Image.Resampling.BICUBIC), (32, 103))
        text(d, 804, 146, 'Before takeover', 28, GOLD, True)
        text(d, 804, 217, 'Both players follow the demo.' if j < 44 else 'The simulator is now live.', 22)
        text(
            d,
            804,
            255,
            'You see the final 3 seconds.' if j < 44 else 'Human inputs still control the POV.',
            22,
        )
        text(d, 804, 352, 'Time until the model takes over', 19, MUTE)
        text(d, 804, 412, f'{(48-j)/16:.2f} s', 52, GOLD, True)
        text(d, 804, 523, 'Left    /    Memory cleared', 21, MUTE, True)
        text(d, 804, 567, 'Right  /    8.25 s of visual history', 21, MINT, True)
        d.rectangle((32, 655, 32 + (j + 1) * 736 // 48, 659), fill=GOLD)
        text(
            d,
            32,
            688,
            'The same checkpoint will control both views from identical simulator states.',
            20,
            MUTE,
        )
        yield im, 1
    elapsed = max(int(x[2][0]) for x in clips.values())
    if elapsed > 128:
        raise ValueError('example extends beyond capture')
    for tick in range(elapsed):
        im, d = page(title, 'MODEL IN CONTROL     /     ¼ SPEED')
        for side, (images, act, stats) in enumerate(clips.values()):
            x = 32 + 620 * side
            color = MINT if side else MUTE
            text(d, x, 113, '8.25 s of visual history' if side else 'Cold start', 24, color, True)
            n = int(stats[0])
            k = min(n - 1, tick)
            assert np.isclose(abs(act[:n, :2]).sum(), stats[3], atol=0.001)
            im.paste(Image.fromarray(images[k // 4]).resize((596, 447), Image.Resampling.BICUBIC), (x, 144))
            d.rectangle((x, 591, x + 595, 595), fill=color)
            done = k == n - 1
            label = ('Won' if stats[1] else 'Lost' if stats[2] else 'Time limit') if done else 'Playing'
            col = (MINT if stats[1] else RED) if done else INK
            text(d, x + 595, 113, label, 23, col, True, 'rm')
            text(d, x, 631, f'{(k+1)/64:.2f} s', 23, INK, True)
            text(d, x + 124, 631, f'Camera   {abs(act[:k+1,:2]).sum():.1f}°', 21, color)
            text(
                d,
                x + 595,
                631,
                f'Mouse 1    {"down" if act[k,9] else "up"}',
                20,
                GOLD if act[k, 9] else MUTE,
                False,
                'rm',
            )
        text(
            d, 32, 686, 'Views freeze on the final observation. Camera totals include both axes.', 19, MUTE
        )
        text(d, 1248, 686, 'MODEL 6.1     /     EPOCH 2', 16, MINT, True, 'rm')
        if tick == elapsed - 1:
            im.save(OUT / f'duel-{num}.jpg', quality=92)
        yield im, 24 if tick == elapsed - 1 else 1


def overview():
    s = json.loads((OUT / 'summary.json').read_text())['human']
    im, d = page('What changed with visual history?', 'MODEL 6.1     /     DUST II')
    text(d, 36, 137, f'{s["n"]} matched handovers, up to three seconds each', 29, INK, True)
    for x, label in [(36, 'History'), (618, 'Mouse 1 used'), (885, 'Wins'), (1168, 'Unresolved')]:
        text(d, x, 222, label, 20, MUTE, True, 'lm' if x == 36 else 'rm')
    for j, (key, label) in enumerate(
        [
            ('cold', 'Cold start'),
            ('previous', 'One frame'),
            ('quarter', '250 ms'),
            ('warm', '8.25 seconds'),
            ('native', 'Native bot  ·  state access'),
        ]
    ):
        y = 277 + 61 * j
        c = MINT if key == 'warm' else GOLD if key == 'native' else INK
        text(d, 36, y, label, 23, c, True)
        for x, k in [(618, 'primary'), (885, 'wins'), (1168, 'unresolved')]:
            text(d, x, y, str(s[key][k]), 25, c, True, 'rm')
    d.line((36, 580, 1248, 580), fill=LINE, width=2)
    text(d, 36, 620, 'The examples show a win and a loss selected from the full evaluation.', 21, MUTE)
    text(d, 36, 665, 'Each handover coincides with a recorded human Mouse 1 onset.', 21, MUTE)
    yield im, 80


def main():
    count = 0
    with np.load(OUT / 'results.npz') as z, av.open(
        str(OUT / 'handover.mp4'), 'w', options={'movflags': '+faststart'}
    ) as video:
        stream = video.add_stream('libx264', rate=16)
        stream.width, stream.height, stream.pix_fmt = 1280, 720, 'yuv420p'
        stream.options = {'crf': '17', 'preset': 'fast', 'threads': '4'}
        for section in (compare(76, 1, z), compare(4, 2, z), overview()):
            for im, repeats in section:
                for _ in range(repeats):
                    for packet in stream.encode(av.VideoFrame.from_image(im)):
                        video.mux(packet)
                    count += 1
        for packet in stream.encode():
            video.mux(packet)
    with av.open(str(OUT / 'handover.mp4')) as check:
        assert sum(1 for _ in check.decode(video=0)) == count
        print('Verified', count, 'frames', count / 16, 'seconds')


if __name__ == '__main__':
    main()
