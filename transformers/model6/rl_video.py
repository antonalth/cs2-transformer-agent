"""Publish verified 16 Hz player and team views from an offline RL capture."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

from .handover_video import text

BG, WHITE, GREY, CYAN, AMBER = '#10161e', '#f3f6fb', '#aec1d1', '#69ead0', '#ffbc87'
LINE = '#303d49'


def timer(seconds):
    return f'{int(seconds)//60:02}:{int(seconds)%60:02}'


def panel(rgb, t, info, records, actions):
    main, *others = info['cameras']
    frames, n = info['frames'], info['team_size']
    dm = info['dm']
    page = Image.new('RGB', (1280, 720), BG)
    page.paste(Image.fromarray(rgb[:, :320]).resize((960, 720), Image.Resampling.BICUBIC))
    draw = ImageDraw.Draw(page)
    left, right = 984, 1256

    def label(x, y, msg, size=15, color=WHITE, align='lm'):
        text(draw, x, y, msg, size, color, True, align)

    step = int(info['checkpoint'].split('/')[-1])//1000
    label(left, 26, info.get('title', f'DUST II   /   {step}K'), 15, CYAN)
    label(right, 26, timer(t/16)+'  /  '+timer(frames/16), 14, GREY, 'rm')
    ffa = info.get('ffa', False)
    label(left, 58, 'Free-for-all' if ffa else 'Deathmatch' if dm else 'Round start', 26)
    players = info.get('players', 2*n)
    label(right, 58, f'{players} players' if ffa else f'{n}v{n}', 18, WHITE, 'rm')
    draw.rectangle((left, 82, right, 85), LINE)
    draw.rectangle((left, 82, left+(right-left)*(t+1)//frames, 85), CYAN)

    # This frame was observed before the current decision. Only count past events.
    history = records[:t, main]
    deaths = np.flatnonzero(history[:, 4])
    age = (t-int(deaths[-1])-1 if len(deaths) else t)/16
    live = bool(records[t, main, 5])
    label(left, 109, ('WORLD' if info.get('solo') else 'PLAYER')+f'  {main+1:02}', 15)
    if not live:
        status, color = 'Out', AMBER
    elif dm and len(deaths) and age < .75:
        status, color = 'Respawn', AMBER
    elif dm:
        status, color = f'Life {len(deaths)+1}    {age:.1f}s', GREY
    else:
        status, color = 'In play', GREY
    label(right, 109, status, 15, color, 'rm')
    for x, name, key in [(left, 'Kills', 3), (left+85, 'Deaths', 4), (left+180, 'Damage', 1)]:
        color = (AMBER if key == 4 else CYAN) if history[-12:, key].any() else WHITE
        label(x, 145, str(int(history[:, key].sum())), 23, color)
        label(x, 166, name, 13, GREY)
    side, forward = actions[t, main, 0, 2:4]
    for j, (key, down) in enumerate(zip('WASD', [forward == 1, side == 1, forward == 2, side == 2])):
        x = left + 40*j
        on = down and live
        draw.rounded_rectangle((x, 186, x+32, 215), 4, fill=CYAN if on else LINE)
        label(x+16, 200, key, 16, BG if on else GREY, 'mm')
    label(right, 200, '16 Hz   ·   1×', 14, GREY, 'rm')
    for j, seat in enumerate(others):
        y = 257 + j*239
        kind = 'World' if info.get('solo') else 'Player' if ffa else 'Teammate'
        label(left, y-18, kind+f'  {seat+1:02}', 15)
        active = records[t, seat, 5] > 0
        refreshed = dm and records[max(0, t-12):t, seat, 4].any()
        if not active or refreshed:
            label(right, y-18, 'Respawn' if active else 'Out', 14, AMBER, 'rm')
        image = Image.fromarray(rgb[:, 320*(j+1):320*(j+2)])
        page.paste(image.resize((272, 204), Image.Resampling.LANCZOS), (left, y))
    return page


@contextmanager
def writer(path, size, crf=16):
    with av.open(str(path), 'w', options={'movflags': '+faststart'}) as file:
        stream = file.add_stream('libx264', rate=16)
        stream.width, stream.height = size
        stream.pix_fmt = 'yuv420p'
        stream.options = {'crf': str(crf), 'preset': 'veryfast', 'threads': '4', 'g': '32'}

        def append(image):
            for packet in stream.encode(av.VideoFrame.from_image(image)):
                file.mux(packet)
        yield append
        for packet in stream.encode():
            file.mux(packet)


def main(name):
    root = Path('/out/video')/name
    info = json.loads((root/'capture.json').read_text())
    with np.load(root/'trace.npz', allow_pickle=False) as z:
        records, actions = z['records'], z['actions']
    main = info['cameras'][0]
    frames = info['frames']
    hits = np.flatnonzero(records[:, main, 1])
    preview = max(0, int(hits[0])-2) if hits.size else min(48, frames-1)
    team, pov = root/f'{name}.mp4', root/f'{name}_pov.mp4'
    checksum = hashlib.sha256()
    with av.open(str(root/'views.mkv')) as src, writer(team, (1280, 720)) as show, \
            writer(pov, (320, 240)) as direct:
        for t, frame in enumerate(src.decode(video=0)):
            rgb = np.ascontiguousarray(frame.to_ndarray(format='rgb24'))
            checksum.update(rgb)
            page = panel(rgb, t, info, records, actions)
            if t in (0, preview, frames//2, frames-1):
                page.save(root/f'frame-{t:04}.png')
            show(page)
            direct(Image.fromarray(rgb[:, :320]))
    if checksum.hexdigest() != info['rgb_sha256']:
        raise ValueError('decoded inputs did not match the recorded observations')
    for path in (team, pov):
        with av.open(str(path)) as clip:
            stream = clip.streams.video[0]
            if stream.average_rate != 16 or sum(1 for _ in clip.decode(video=0)) != frames:
                raise ValueError(f'frame rate or length mismatch in {path}')
            print('Verified', path, frames, 'frames', frames/16, 'seconds')
    for label, key in [('damage', 1), ('kill', 3), ('death', 4)]:
        print(label, (np.flatnonzero(records[:, main, key])/16).tolist())


def scoreboard(name, *, results=None):
    """Uncut solo camera with the complete lobby's score reconstructed after each action."""
    root = Path('/out/video')/name
    info = json.loads((root/'capture.json').read_text())
    if not info.get('solo') or info['frames'] != 960:
        raise ValueError('expected a full solo capture')
    lane = info['cameras'][0]
    if results is None:
        results = Path('/out/persistent')/name
    with np.load(results/f"{info['seed']}.npz") as z:
        victim = z['eliminations'][:, lane]
        seat = int(z['outcome'][lane, 6])
        rec = z['records'][:, lane]
    with np.load(root/'trace.npz') as z:
        np.testing.assert_array_equal(rec, z['records'][:, lane])
    t, v = np.where((victim != 0) & (victim != 31))
    owner = victim[t, v].astype(int)-1
    relevant = owner != v
    score = np.zeros_like(victim, dtype=int)
    np.add.at(score, (t[relevant], owner[relevant]), 1)
    np.testing.assert_array_equal(score[:, seat], rec[:, 3])
    np.testing.assert_array_equal(victim[:, seat] > 0, rec[:, 4] > 0)
    score = score.cumsum(0)
    own = score[:, seat]
    peers = np.delete(score, seat, 1)
    top = peers.max(1)
    rank = 1+(peers > own[:, None]).sum(1)+.5*(peers == own[:, None]).sum(1)
    deaths = rec[:, 4].cumsum()
    checksum = hashlib.sha256()
    path = root/'scoreboard.mp4'
    scale = 116/max(1, score.max())
    with av.open(str(root/'views.mkv')) as movie, writer(path, (960, 540), crf=21) as show:
        for i, frame in enumerate(movie.decode(video=0)):
            rgb = np.ascontiguousarray(frame.to_ndarray(format='rgb24'))
            checksum.update(rgb)
            page = Image.new('RGB', (960, 540), BG)
            page.paste(Image.fromarray(rgb[:, :320]).resize((720, 540), Image.Resampling.BICUBIC))
            draw = ImageDraw.Draw(page)
            def label(y, msg, size=15, color=WHITE, right=False):
                text(draw, 939 if right else 741, y, msg, size, color, True, 'rm' if right else 'lm')
            label(30, 'DUST II    /    FFA', 16, CYAN)
            label(55, f"Normal    ·    {info['players']} players", 14, GREY)
            draw.line((741, 79, 940, 79), LINE, 2)
            label(106, 'Match rank', 15, GREY)
            label(150, f'{rank[i]:g}', 46)
            label(158, f"of {info['players']}", 16, GREY, True)
            label(210, 'Policy kills', 16, CYAN)
            label(210, str(own[i]), 23, CYAN, True)
            label(246, 'Best bot', 16, AMBER)
            label(246, str(top[i]), 23, AMBER, True)
            label(282, 'Deaths', 16)
            label(282, str(int(deaths[i])), 23, WHITE, True)
            for y in (330, 388, 446):
                draw.line((741, y, 939, y), LINE)
            for values, color in [(top, AMBER), (own, CYAN)]:
                points = [(741+198*j/959, 446-scale*values[j]) for j in range(0, i, 4)]
                x, y = 741+198*i/959, 446-scale*values[i]
                if points:
                    draw.line([*points, (x, y)], color, 2)
                draw.ellipse((x-3, y-3, x+3, y+3), fill=color)
            label(476, '1×   /   16 Hz', 14, GREY)
            label(476, timer((i+1)/16)+' / 01:00', 14, WHITE, True)
            label(513, info.get('source_label', 'Offline simulator'), 13, GREY)
            show(page)
            if i == 959:
                page.save(root/'scoreboard.png')
    if checksum.hexdigest() != info['rgb_sha256']:
        raise ValueError('camera checksum mismatch')
    with av.open(str(path)) as clip:
        if clip.streams.video[0].average_rate != 16 or sum(1 for _ in clip.decode(video=0)) != 960:
            raise ValueError('missing frames')
    print(path, path.stat().st_size, 'bytes', own[-1], top[-1], rank[-1])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--compare', help='second solo recording with camera traces')
    parser.add_argument('--labels', nargs=2, default=('Previous policy', 'Updated policy'),
                        help='left and right labels for a comparison')
    parser.add_argument('--scoreboard', action='store_true', help='render one solo world and its live standings')
    args = parser.parse_args()
    if not args.name.isidentifier():
        parser.error('expected a capture identifier')
    if args.scoreboard:
        scoreboard(args.name)
    elif args.compare:
        if not args.compare.isidentifier():
            parser.error('expected a comparison capture identifier')
        from .rl_dm_film import compare
        compare(args.name, args.compare, args.labels)
    else:
        main(args.name)
