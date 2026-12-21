"""Cut a real-time highlight reel from the three solo evaluation cameras."""
import argparse
import hashlib
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

from .handover_video import text
from .rl_video import writer


# Hand-selected edits for the first confirmation capture. Camera indices and
# decision indices are zero-based. The end frame is excluded.
CUTS = [(0, 0, 84), (2, 625, 669), (2, 105, 162), (1, 443, 485),
        (2, 3, 36), (2, 792, 891), (0, 448, 562)]
SIZE = (960, 810)
FPS = 16
DARK, LIGHT, MUTE, MINT = '#10161e', '#f7f8fb', '#b3c1cf', '#61ebcd'


def read_capture(root, info):
    with np.load(root/'trace.npz', allow_pickle=False) as trace:
        records = trace['records']
    with np.load(Path('/out/persistent')/root.name/f"{info['seed']}.npz", allow_pickle=False) as log:
        np.testing.assert_array_equal(records, log['records'][:, :records.shape[1]])
        # Each victim slot records its attacker's slot + 1. Check credit against
        # this run's policy slot in each independent world.
        for cam in info['cameras']:
            slot = int(log['outcome'][cam, 6])
            victims = log['eliminations'][:, cam] == slot+1
            victims[:, slot] = False
            np.testing.assert_array_equal(victims.sum(1), records[:, cam, 3])
    rgb = np.empty((len(records), 240, 960, 3), dtype=np.uint8)
    with av.open(str(root/'views.mkv')) as src:
        count = 0
        for frame in src.decode(video=0):
            rgb[count] = frame.to_ndarray(format='rgb24')
            count += 1
    if count != len(records) or hashlib.sha256(rgb).hexdigest() != info['rgb_sha256']:
        raise ValueError('capture does not reproduce the RGB observations')
    return rgb, records


def compose(pov, clip, progress, kills, age):
    image = Image.new('RGB', SIZE, DARK)
    image.paste(Image.fromarray(pov).resize((960, 720), Image.Resampling.BICUBIC), (0, 90))
    draw = ImageDraw.Draw(image)
    for x in (24, 37):
        draw.polygon([(x, 65), (x+10, 20), (x+18, 20), (x+8, 65)], fill=MINT)
    text(draw, 77, 29, 'Dust II   /   Highlights', 26, LIGHT, True)
    text(draw, 77, 61, 'Model 6    ·    Solo FFA    ·    23 bots    ·    1× speed', 16, MUTE)
    text(draw, 573, 29, 'CLIP', 14, MUTE, True)
    text(draw, 573, 58, f'{clip+1:02} / {len(CUTS):02}', 23, LIGHT, True)
    draw.line((699, 20, 699, 67), fill='#3c4855', width=2)
    text(draw, 728, 29, 'REEL KILLS', 14, MUTE, True)
    text(draw, 727, 58, f'{kills:02}', 28, MINT if age <= 12 else LIGHT, True)
    if age <= 12:
        draw.rounded_rectangle((836, 23, 934, 64), radius=7, fill=MINT)
        text(draw, 885, 43, '+1 KILL', 19, DARK, True, 'mm')
    for i in range(len(CUTS)):
        x0, x1 = 960*i//len(CUTS), 960*(i+1)//len(CUTS)-5
        draw.rectangle((x0, 85, x1, 89), fill=MINT if i < clip else '#34404e')
        if i == clip:
            draw.rectangle((x0, 85, x0+int(progress*(x1-x0)), 89), fill=MINT)
    return image


def main(name):
    root = Path('/out/video')/name
    info = json.loads((root/'capture.json').read_text())
    if not (info['solo'] and info['players'] == 24 and info['seed'] == 795003
            and info['cameras'] == [0, 1, 2] and info['frames'] == 60*FPS):
        raise ValueError('edits require the original solo confirmation setup')
    rgb, records = read_capture(root, info)
    edits = []
    offset = 0
    for cam, start, end in CUTS:
        segment = records[start:end, cam]
        events = np.flatnonzero(segment[:, 3])
        if (segment[:, 4].any() or not len(events) or events[-1] >= len(segment)-1
                or segment[:, 3].max() > 1):
            raise ValueError('each clip must have distinct visible kill events within one life')
        edits.append(dict(camera=cam, start=start, end=end, reel_start=offset,
                          kill_frames=(start+events).tolist(), confirmation_frames=(offset+events+1).tolist()))
        offset += end-start
    output = root/'dust2_solo_highlights.mp4'
    temp = output.with_suffix('.partial.mp4')
    for crf in (16, 19, 22, 25, 28):
        kills = 0
        with writer(temp, SIZE, crf) as append:
            for i, (cam, start, end) in enumerate(CUTS):
                age = FPS
                for t in range(start, end):
                    # An action occurs after its input frame. Announce a kill
                    # only when the ensuing observation appears on screen.
                    if t > start and records[t-1, cam, 3]:
                        kills += 1
                        age = 1
                    pov = rgb[t, :, 320*cam:320*(cam+1)]
                    append(compose(pov, i, (t+1-start)/(end-start), kills, age))
                    age += 1
        if temp.stat().st_size < 20_000_000:
            break
    else:
        raise ValueError('MP4 exceeded byte limit')
    with av.open(str(temp)) as video:
        stream = video.streams.video[0]
        if (stream.average_rate != FPS or stream.codec_context.name != 'h264'
                or (stream.width, stream.height) != SIZE or stream.pix_fmt != 'yuv420p'):
            raise ValueError('invalid MP4 stream')
        decoded = 0
        for frame in video.decode(video=0):
            if frame.pts*frame.time_base*FPS != decoded:
                raise ValueError('unexpected frame timing')
            decoded += 1
    if decoded != offset or kills != sum(len(e['kill_frames']) for e in edits):
        raise ValueError('incomplete reel')
    temp.replace(output)
    result = dict(name=name, seed=info['seed'], fps=FPS, frames=offset, seconds=offset/FPS,
                  kills=kills, crf=crf, bytes=output.stat().st_size, edits=edits)
    output.with_suffix('.json').write_text(json.dumps(result, indent=2))
    print(output, result['seconds'], 'seconds', kills, 'kills', result['bytes'], 'bytes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    args = parser.parse_args()
    if not args.name.isidentifier():
        parser.error('expected a capture identifier')
    main(args.name)
