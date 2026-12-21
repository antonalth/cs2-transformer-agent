"""Reconcile a timed private Gamescope capture with delivered client controls."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import re

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from highlights import timeline
from human_video import tile
from match_report import latency


FPS = 60
BG, WHITE, GREEN, GOLD = '#0e1722', '#eff4fc', '#6ce3ca', '#ffc089'


@contextmanager
def writer(dest, rate):
    with av.open(str(dest), 'w', options={'movflags': '+faststart'}) as out:
        stream = out.add_stream('libx264', rate=FPS)
        stream.width, stream.height, stream.pix_fmt = 640, 544, 'yuv420p'
        stream.options = dict(crf='18', maxrate=rate, bufsize='2500k',
                              g='120', preset='veryfast', threads='5')

        def append(image):
            for packet in stream.encode(av.VideoFrame.from_image(image)):
                out.mux(packet)
        yield append
        for packet in stream.encode():
            out.mux(packet)


def main(root, dest):
    log = (root/'server.log').read_text()
    policy = (root/'policy.log').read_text()
    key, duration = re.search(r'Timed preview finished (\d+) (\d+) seconds', policy).groups()
    duration = int(duration)
    start = int(re.search(rf'\[Arena\] Match {key} start (\d+) 0', log)[1])/1000
    log = log.split(f'[Arena] Match {key} start ', 1)[1]
    if 'physical client' not in log or 'bots=23' not in log:
        raise ValueError('missing direct client or opponent roster')
    kills, deaths = [np.array([int(t)/1000 for t in re.findall(rf'\[Arena\] {tag} (\d+)',log)])
                     for tag in ('Frag', 'Death')]
    with np.load(root/'trace.npz', allow_pickle=False) as t:
        if str(t['planner']) != 'roam63a/rank':
            raise ValueError('unexpected planner')
        events = t['events']
        idx = np.searchsorted(t['frame_ns'], events['frame'])
        np.testing.assert_array_equal(t['frame_ns'][idx], events['frame'])
        routed = t['routed'][idx]
        if not routed.any() or not (np.diff(events['sent']) >= 0).all():
            raise ValueError('no ranked navigation or invalid clock')
    sent = events['sent']/1e9
    used = routed[events['tick']==0]
    summary = dict(duration=duration, kills=int(kills.searchsorted(start+duration)),
                   deaths=int(deaths.searchsorted(start+duration)), route_delivered=int(used.sum()),
                   route_fraction=float(used.mean()), timing=latency(root/'trace.npz'))
    print(summary)
    full, active = dest.with_suffix('.mp4'), dest.with_name(dest.name+'-active.mp4')
    bold = ImageFont.truetype('/fonts/DejaVuSans-Bold.ttf', 14)
    small = ImageFont.truetype('/fonts/DejaVuSans.ttf', 14)
    page = Image.new('RGB',(640,544),BG)
    d = ImageDraw.Draw(page)
    d.text((14,16),'MODEL 6.3',font=bold,fill=GREEN,anchor='lm')
    d.text((117,16),'Private CS2    /    Dust II    /    Deathmatch',font=small,fill=WHITE,anchor='lm')
    present = 0
    with (root/'game.mjpg').open('rb') as src, writer(full,'1190k') as show, writer(active,'2350k') as cut:
        times, offsets = timeline(src)
        clock = start+np.arange(duration*FPS)/FPS
        right = times.searchsorted(clock).clip(1,len(times)-1)
        indices = right-(times[right]-clock > clock-times[right-1]).astype(int)
        last = -1
        for j, (now, ix) in enumerate(zip(clock,indices)):
            image = page.copy()
            draw = ImageDraw.Draw(image)
            # Use only inputs already sent to the game at this capture timestamp.
            i = sent.searchsorted(times[ix],side='right')-1
            visible = abs(times[ix]-now) <= .045
            valid = visible and i >= 0 and times[ix]-sent[i] <= .1
            if visible:
                if last != ix:
                    rgb = tile(offsets, ix)
                    last = ix
                image.paste(rgb,(0,32))
            else:
                msg = 'Waiting for respawn' if deaths.size and np.any((now-deaths>=0)&(now-deaths<4)) else 'No active capture'
                draw.text((320,272),msg,font=bold,fill=WHITE,anchor='mm')
            label, color = ('6.3 navigation',GREEN) if valid and routed[i] else ('D base policy',GOLD)
            if not valid:
                label, color = 'No active input', WHITE
            draw.text((14,528),label,font=bold,fill=color,anchor='lm')
            draw.text((626,16),f'Match  {j//FPS//60:02d}:{j//FPS%60:02d}',font=bold,fill=WHITE,anchor='rm')
            draw.text((626,528),f'Kills  {kills.searchsorted(now)}     Deaths  {deaths.searchsorted(now)}',
                      font=small,fill=WHITE,anchor='rm')
            for b,(key,bit) in enumerate(zip('WASD',(2,0,3,1))):
                x = 255+34*b
                down = valid and int(events['keys'][i]) & (1<<bit)
                draw.rounded_rectangle((x,517,x+27,538),4,fill=color if down else '#2c3b4e')
                draw.text((x+14,527),key,font=bold,fill=BG if down else WHITE,anchor='mm')
            show(image)
            if valid:
                if present < 60*FPS:
                    cut(image)
                present += 1
            if j in (FPS*8, FPS*40, FPS*80):
                image.save(dest.with_name(dest.name+f'-{j//FPS}.png'))
    summary['active_seconds'] = present/FPS
    for path, frames in [(active,min(present,60*FPS)),(full,duration*FPS)]:
        with av.open(str(path)) as clip:
            if clip.streams.video[0].average_rate != FPS or sum(1 for _ in clip.decode(video=0)) != frames:
                raise ValueError('incomplete video')
        print('Verified',path,frames,path.stat().st_size)
    dest.with_suffix('.json').write_text(json.dumps(summary,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    args = parser.parse_args()
    if not args.name.isidentifier():
        parser.error('expected a preview identifier')
    main(Path('/results')/args.name,Path('/media')/args.name)
