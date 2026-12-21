"""Assemble a verified minute of highlights, then nine minutes of six independent POVs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

from .handover_video import text
from .rl_reel import frames, FPS, BG, GOLD, MINT, INK, RULE, MUTED
from .rl_video import writer, timer

SIZE = (1920, 1080)
FRAMES = 60*FPS
CRF = 23


def camera(folder, seed, lane):
    rgb = np.load(folder/f'{seed}_{lane}.npy', mmap_mode='r')
    expected = json.loads((folder/f'{seed}.json').read_text())[str(lane)]
    if rgb.shape != (FRAMES, 240, 320, 3) or hashlib.sha256(rgb).hexdigest() != expected:
        raise ValueError(f'camera verification failed {seed} {lane}')
    return rgb


def opening(folder, reference, edits, label):
    clips = []
    for edit in edits:
        seed, lane, a, b = (edit[k] for k in ('seed', 'lane', 'start', 'end'))
        rgb = camera(folder, seed, lane)
        with np.load(reference/f'{seed}.npz') as raw:
            pos = raw['positions'][a:b, lane]
            rec = raw['records'][a:b, lane]
            if rec[:, 4].any() or (a+np.flatnonzero(rec[:, 3])).tolist() != edit['kill_frames']:
                raise ValueError('mismatched highlight')
        clips.append((edit, rgb[a:b], pos))
    for image in frames(clips, label):
        yield image.resize(SIZE, Image.Resampling.BICUBIC)


@lru_cache(maxsize=1024)
def header(pov, kills, deaths, event, second):
    strip = Image.new('RGB', (640, 60), BG)
    draw = ImageDraw.Draw(strip)
    text(draw, 21, 29, f'POV  {pov:02}', 21, MINT, True)
    draw.line((140, 16, 140, 43), RULE, 2)
    text(draw, 163, 29, f'{kills:02} K', 23, INK, True)
    text(draw, 253, 29, f'{deaths:02} D', 23, MUTED, True)
    if event:
        draw.rounded_rectangle((350, 12, 453, 46), 5, GOLD if event == 'KILL' else '#ef978c')
        text(draw, 402, 29, event, 17, BG, True, 'mm')
    text(draw, 615, 29, timer(second), 20, INK, True, 'rm')
    return strip


def six(folder, reference, games, offset):
    panels = []
    for seed, lane in games:
        rgb = camera(folder, seed, lane)
        with np.load(reference/f'{seed}.npz') as raw:
            rec = raw['records'][:, lane, 3:5].astype(int)
        score = np.vstack((np.zeros((1, 2), dtype=int), rec.cumsum(0)))
        last = np.maximum.accumulate(np.where(rec.any(1), np.arange(FRAMES), -100))
        panels.append((rgb, rec, score, last))
    if len(panels) != 6:
        raise ValueError('expected six complete games')
    for t in range(FRAMES):
        image = Image.new('RGB', SIZE, BG)
        for j, (rgb, rec, score, last) in enumerate(panels):
            x, y = 640*(j%3), 540*(j//3)
            # Scores reflect the preceding input. Resolve any last-tick event
            # on the final frame because there is no further observation.
            n = t if t < FRAMES-1 else FRAMES
            event = ''
            if n and n-last[n-1] <= 9:
                event = 'KILL' if rec[last[n-1], 0] else 'DEATH'
            strip = header(offset+j+1, *score[n], event, n//FPS)
            image.paste(strip, (x, y))
            image.paste(Image.fromarray(rgb[t]).resize((640, 480), Image.Resampling.BICUBIC), (x, y+60))
        yield image


def encode(job):
    folder, label, i = job
    doc = json.loads((folder/'plan.json').read_text())
    reference = Path('/out/persistent')/doc['reference']
    dest = folder/('opener.mp4' if i == 0 else f'six-{i:02}.mp4')
    temp = dest.with_suffix('.partial.mp4')
    start = (i-1)*6
    video = (six(folder, reference, doc['full'][start:start+6], start) if i else
             opening(folder, reference, doc['clips'], label))
    count = 0
    with writer(temp, SIZE, CRF) as append:
        for image in video:
            append(image)
            count += 1
    if count != FRAMES:
        raise ValueError('wrong chapter length')
    temp.replace(dest)
    print(dest, dest.stat().st_size, 'bytes', flush=True)
    return dest


def join(files, path):
    with av.open(str(path), 'w', options={'movflags': '+faststart'}) as out:
        for i, file in enumerate(files):
            with av.open(str(file)) as src:
                track = src.streams.video[0]
                if not i:
                    stream = out.add_stream_from_template(track)
                    params = track.codec_context.extradata
                if track.codec_context.extradata != params or track.average_rate != FPS:
                    raise ValueError('incompatible chapters')
                duration = FRAMES / FPS / track.time_base
                if not duration.is_integer():
                    raise ValueError('fractional chapter timestamps')
                for packet in src.demux(track):
                    if packet.dts is None:
                        continue
                    packet.pts += i*int(duration)
                    packet.dts += i*int(duration)
                    packet.stream = stream
                    out.mux(packet)


def verify(path, expected):
    with av.open(str(path)) as src:
        stream = src.streams.video[0]
        if (stream.codec_context.name != 'h264' or stream.average_rate != FPS
                or (stream.width, stream.height) != SIZE or stream.pix_fmt != 'yuv420p'):
            raise ValueError('incorrect movie format')
        stream.thread_type = 'AUTO'
        stream.thread_count = 8
        frames_read = 0
        for frame in src.decode(video=0):
            if frame.pts*frame.time_base*FPS != frames_read:
                raise ValueError(f'noncontinuous video at frame {frames_read}')
            frames_read += 1
        if frames_read != expected or stream.duration*stream.time_base*FPS != expected:
            raise ValueError('wrong movie length')


def main(name, label):
    folder = Path('/out/video')/name
    doc = json.loads((folder/'plan.json').read_text())
    all_games = list(map(tuple, doc['full']))+[(c['seed'], c['lane']) for c in doc['clips']]
    if len(doc['full']) != 54 or len(doc['clips']) != 10 or len(set(all_games)) != 64:
        raise ValueError('need 64 distinct POVs')
    with ProcessPoolExecutor(max_workers=6) as pool:
        chapters = list(pool.map(encode, [(folder, label, i) for i in range(10)]))
    partial = folder/'dust2.partial.mp4'
    join(chapters, partial)
    verify(partial, 10*FRAMES)
    output = folder/'dust2.mp4'
    partial.replace(output)
    opener = folder/'highlights.mp4'
    if chapters[0].stat().st_size < 20_000_000:
        if not opener.exists():
            opener.hardlink_to(chapters[0])
    else:
        for quality in (26, 29, 32):
            with writer(opener, SIZE, quality) as append:
                for image in opening(folder, Path('/out/persistent')/doc['reference'], doc['clips'], label):
                    append(image)
            if opener.stat().st_size < 20_000_000:
                break
        else:
            raise ValueError('highlight export exceeds 20 MB')
    verify(opener, FRAMES)
    info = dict(checkpoint=doc['checkpoint'], frames=10*FRAMES, seconds=600, rate=FPS,
                bytes=output.stat().st_size, highlight_bytes=opener.stat().st_size,
                kills_in_highlights=sum(len(c['kill_frames']) for c in doc['clips']), full_games=54)
    (folder/'movie.json').write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--label', required=True)
    a = p.parse_args()
    if not a.name.isidentifier():
        p.error('supply a simple identifier')
    main(a.name, a.label)
