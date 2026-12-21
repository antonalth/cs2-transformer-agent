"""Make a short, real-time reel from full or partial solo FFA replays."""
import argparse
import json
import math
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .handover_video import text
from .rl_highlights import FPS, read_capture
from .rl_video import timer, writer


ROOT = Path('/out')
SIZE = (1280, 720)
INK, MUTED, BG, RULE = '#f4f6fa', '#a8b7c8', '#0d141d', '#2b394a'
MINT, GOLD = '#66f1ce', '#ffbf67'


def backdrop():
    # Same 32-unit grid as rl_dm_compare.paths. The backdrop shows human
    # positions in Dust II demos. Only the policy's own trail is drawn on it.
    with np.load(ROOT/'team_priors.npz') as priors:
        rows = priors['scene'][..., :90].reshape(-1, 9)
        xy = rows[rows[:, 7] > 0, :2]
    counts = np.histogram2d(*xy.T, bins=144, range=((-2400, 2208), (-1250, 3358)))[0]
    mask = Image.fromarray(np.clip(np.log1p(counts.T[::-1])*75, 0, 255).astype('uint8'))
    mask = mask.filter(ImageFilter.MaxFilter(3)).resize((264, 264), Image.Resampling.BICUBIC)
    grid = Image.new('RGB', mask.size, '#141f2b')
    d = ImageDraw.Draw(grid)
    for i in range(0, 265, 33):
        d.line((i, 0, i, 264), '#1f2c3a')
        d.line((0, i, 264, i), '#1f2c3a')
    grid.paste('#35485b', (0, 0, 264, 264), mask)
    return grid


def load_clip(reference, config, name, lane, start, end):
    root = ROOT/'video'/name
    info = json.loads((root/'capture.json').read_text())
    seed = info['seed']
    if (seed not in config['seeds'] or not config['solo'] or not config['ffa']
            or config['duration'] != 60 or config['players'] != 24
            or any(info[k] != config[k] for k in (
                'checkpoint_hash', 'simulator_hash', 'players', 'worlds', 'level', 'ffa', 'solo'))
            or not 0 <= start < end <= info['frames']):
        raise ValueError('incompatible recording or edit range')
    cam = info['cameras'].index(lane)
    rgb, records = read_capture(root, info)
    with np.load(reference/f'{seed}.npz') as original, np.load(
            ROOT/'persistent'/name/f'{seed}.npz') as replay:
        n = len(records)
        # A partial replay ends early. Its outcome is incomplete. Check all
        # observations up to that point and source final scores from the full game.
        for key in ('positions', 'records', 'camera', 'eliminations'):
            np.testing.assert_array_equal(original[key][:n, lane], replay[key][:, lane])
        events = original['eliminations'][:, lane]
        seat = int(original['outcome'][lane, 6])
        rec = original['records'][:, lane]
        pose = original['positions'][start:end, lane]
    if len(rec) != 60*FPS or seat >= events.shape[1]:
        raise ValueError('expected one complete lobby')
    t, victim = np.where((events > 0) & (events != 31))
    owner = events[t, victim].astype(int)-1
    scores = np.bincount(owner[owner != victim], minlength=events.shape[1])
    np.testing.assert_equal(scores[seat], rec[:, 3].sum())
    bot = int(np.delete(scores, seat).max())
    segment = rec[start:end]
    hits = np.flatnonzero(segment[:, 3])
    if (not len(hits) or hits[-1] >= len(segment)-1 or segment[:, 4].any()
            or segment[:, 3].max() > 1):
        raise ValueError('expected distinct kills followed by visible frames in a single life')
    edit = dict(capture=name, seed=seed, lane=lane, start=start, end=end,
                kill_frames=(hits+start).tolist(), kills=int(scores[seat]),
                deaths=int(rec[:, 4].sum()), best_bot=bot)
    return edit, rgb[start:end, :, 320*cam:320*(cam+1)].copy(), pose


def frames(clips, label):
    grid = backdrop()
    for i, (edit, rgb, pose) in enumerate(clips):
        page = Image.new('RGB', SIZE, BG)
        page.paste(grid, (988, 149))
        d = ImageDraw.Draw(page)
        text(d, 988, 37, label, 16, MINT, True)
        text(d, 1252, 37, f'{i+1:02} / {len(clips):02}', 16, MUTED, True, 'rm')
        text(d, 986, 81, 'Dust II', 39, INK, True)
        text(d, 988, 120, 'Free-for-all   ·   23 bots', 18, MUTED)
        d.line((988, 528, 1252, 528), RULE, 2)
        text(d, 988, 558, 'FINAL SCORE', 15, MUTED, True)
        if edit['kills'] > edit['best_bot']:
            text(d, 1252, 558, '1ST PLACE', 15, GOLD, True, 'rm')
        text(d, 988, 594, 'Policy', 20, INK)
        text(d, 1252, 594, f"{edit['kills']} K   /   {edit['deaths']} D", 21, INK, True, 'rm')
        text(d, 988, 629, 'Best bot', 20, MUTED)
        text(d, 1252, 629, f"{edit['best_bot']} K", 21, MUTED, True, 'rm')
        d.line((988, 659, 1252, 659), RULE, 2)
        text(d, 988, 689, 'Simulator    /    1×', 16, MUTED)
        for j in range(len(clips)):
            d.rectangle((960+320*j//len(clips), 0, 1276-320*(len(clips)-j-1)//len(clips), 5),
                        fill=MINT if j < i else RULE)
        xy = (pose[:, :2]-[-2400, 3358])*[264/4608, -264/4608] + [988, 149]
        path = [tuple(p) for p in xy]
        count, age = 0, FPS
        for k, view in enumerate(rgb):
            image = page.copy()
            image.paste(Image.fromarray(view).resize((960, 720), Image.Resampling.BICUBIC))
            draw = ImageDraw.Draw(image)
            tick = edit['start']+k
            # Frame t is the input to action t. Award it on the next observation.
            if tick-1 in edit['kill_frames']:
                count += 1
                age = 0
            x, y = path[k]
            if k:
                draw.line(path[:k+1], fill=MINT, width=3, joint='curve')
            theta = math.radians(-pose[k, 3])
            arrow = [(x+length*math.cos(theta+a), y+length*math.sin(theta+a))
                     for a, length in ((-.36, 17), (0, 23), (.36, 17), (0, 8))]
            draw.polygon(arrow, fill=MINT)
            draw.ellipse((x-7, y-7, x+7, y+7), fill=MINT, outline=BG, width=2)
            if age < 10:
                r = 9+age
                draw.ellipse((x-r, y-r, x+r, y+r), outline=GOLD, width=2)
                draw.rounded_rectangle((1190, 451, 1252, 491), 7, GOLD)
                text(draw, 1221, 471, '+1', 23, BG, True, 'mm')
            text(draw, 986, 470, str(count), 62, GOLD if age < 10 else INK, True)
            text(draw, 1047, 474, 'CLIP KILLS', 17, MUTED, True)
            text(draw, 1252, 689, timer(tick/FPS), 16, INK, True, 'rm')
            left = 960+320*i//len(clips)
            draw.rectangle((left, 0, left+int((320/len(clips)-4)*(k+1)/len(rgb)), 5), fill=MINT)
            yield image
            age += 1
        if count != len(edit['kill_frames']):
            raise ValueError('missing a visible confirmation')


def main(args):
    reference = ROOT/'persistent'/args.reference
    config = json.loads((reference/'run.json').read_text())
    clips = []
    seen = set()
    total = 0
    for name, lane, start, end in args.cut:
        if not name.isidentifier():
            raise ValueError('invalid capture name')
        clip = load_clip(reference, config, name, int(lane), int(start), int(end))
        edit, rgb, _ = clip
        edit['reel_start'] = total
        for t in edit['kill_frames']:
            event = (edit['seed'], edit['lane'], t)
            if event in seen:
                raise ValueError('repeated kill')
            seen.add(event)
        clips.append(clip)
        total += len(rgb)
    root = ROOT/'video'/args.name
    root.mkdir(exist_ok=True)
    output = root/'highlights.mp4'
    temp = root/'highlights.partial.mp4'
    for crf in (17, 20, 23, 26, 29):
        with writer(temp, SIZE, crf) as append:
            for frame in frames(clips, args.label):
                append(frame)
        if temp.stat().st_size < 20_000_000:
            break
    else:
        raise ValueError('reel exceeds 20 MB')
    with av.open(str(temp)) as movie:
        stream = movie.streams.video[0]
        if (stream.average_rate != FPS or stream.codec_context.name != 'h264'
                or stream.pix_fmt != 'yuv420p' or (stream.width, stream.height) != SIZE):
            raise ValueError('incorrect output format')
        decoded = 0
        for frame in movie.decode(video=0):
            if frame.pts*frame.time_base*FPS != decoded:
                raise ValueError('incorrect frame timing')
            decoded += 1
        if decoded != total:
            raise ValueError('missing frames')
    temp.replace(output)
    report = dict(reference=args.reference, checkpoint=config['checkpoint'], label=args.label,
                  fps=FPS, frames=total, seconds=total/FPS, kills=len(seen), crf=crf,
                  bytes=output.stat().st_size, edits=[clip[0] for clip in clips])
    output.with_suffix('.json').write_text(json.dumps(report, indent=2))
    print(output, total/FPS, 'seconds', len(seen), 'kills', report['bytes'], 'bytes')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('reference', help='full evaluation supplying the final standings')
    p.add_argument('--label', default='MODEL 6')
    p.add_argument('--cut', nargs=4, action='append', required=True, metavar=('REPLAY', 'LANE', 'START', 'END'))
    a = p.parse_args()
    if not a.name.isidentifier() or not a.reference.isidentifier():
        p.error('supply valid output and reference identifiers')
    main(a)
