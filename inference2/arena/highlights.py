"""Cut ten six-second game clips around kills logged by the private server."""
import argparse
from bisect import bisect_left
from contextlib import ExitStack
import io
import json
from pathlib import Path
import re
import struct

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS = 60
LENGTH = 6
N = 10
GEAR = ('AK', 'GLOCK', 'AWP', 'SCOUT')


def timeline(src):
    times, offsets = [], []
    while header := src.read(12):
        if len(header)!=12:
            break
        ts, length = struct.unpack('<QI', header)
        if not 100 < length < 4_000_000:
            raise ValueError('bad frame length')
        times.append(ts/1e9)
        offsets.append((src,src.tell(),length))
        src.seek(length,1)
    if len(times)<FPS*LENGTH*N or not np.all(np.diff(times)>0):
        raise ValueError('insufficient or unordered game capture')
    return np.array(times),offsets


def select(times, log):
    frags = [(int(t)/1000,head=='True',int(tick)) for t,head,tick in
             re.findall(r'\[Arena\] Frag (\d+) head=(True|False) tick=(\d+)',log)]
    if not frags:
        raise ValueError('no kill timestamps')
    starts = np.r_[0,np.flatnonzero(np.diff(times)>.14)+1]
    ends = np.r_[starts[1:]-1,len(times)-1]
    candidates = []
    for a,b in zip(times[starts],times[ends]):
        if b-a < LENGTH+.18:
            continue
        for t,_,_ in frags:
            if not a+.45<t<b-.22:
                continue
            for lead in (1.4,2.4,3.8,4.6):
                s = max(a+.1,min(t-lead,b-LENGTH-.04))
                events = [(round(dt-s,3),head,tick) for dt,head,tick in frags if s+.25<dt<s+LENGTH-.22]
                if not events:
                    continue
                gear = min(events[0][2]//9600,3)
                # Favour streaks, visible lead-in and a short follow-through.
                score = (4*len(events)+.45*sum(e[1] for e in events)
                         -.18*abs(events[0][0]-1.8)-.5*abs(events[-1][0]-4.75))
                candidates.append(dict(start=s,score=score,gear=gear,events=events))
    clips = []
    while candidates and len(clips)<N:
        # Cover each available loadout before choosing the remaining streaks.
        used = {c['gear'] for c in clips}
        pool = [c for c in candidates if c['gear'] not in used]
        clip = max(pool or candidates,key=lambda x:x['score']-.65*sum(c['gear']==x['gear'] for c in clips))
        clips.append(clip)
        candidates = [x for x in candidates if abs(x['start']-clip['start'])>=LENGTH]
    if len(clips)!=N:
        raise ValueError(f'only {len(clips)} usable windows')
    return sorted(clips,key=lambda x:x['start'])


def encode(times, offsets, clips, dest):
    bold = ImageFont.truetype('/fonts/DejaVuSans-Bold.ttf',13)
    small = ImageFont.truetype('/fonts/DejaVuSans-Bold.ttf',11)
    with av.open(str(dest),'w',options={'movflags':'+faststart'}) as output:
        stream = output.add_stream('libx264',rate=FPS)
        stream.width,stream.height,stream.pix_fmt = 640,480,'yuv420p'
        stream.options = {'crf':'17','maxrate':'2200k','bufsize':'3200k',
                          'g':'120','preset':'fast','threads':'6'}
        for number,clip in enumerate(clips,1):
            last = None
            for j in range(FPS*LENGTH):
                t = j/FPS
                clock = clip['start']+t
                index = bisect_left(times,clock)
                if index and clock-times[index-1] < times[index]-clock:
                    index -= 1
                if abs(clock-times[index])>.08:
                    raise ValueError('capture discontinuity')
                if index!=last:
                    src,pos,size = offsets[index]
                    src.seek(pos)
                    frame = Image.open(io.BytesIO(src.read(size))).convert('RGB')
                    if frame.size!=(640,480):
                        raise ValueError('unexpected client resolution')
                    last = index
                image = frame.copy()
                draw = ImageDraw.Draw(image,'RGBA')
                draw.rounded_rectangle((10,10,122,49),radius=6,fill=(9,17,25,196))
                draw.rectangle((10,16,12,43),fill=(103,238,205,255))
                draw.text((20,14),'M6  /  DUST II',font=bold,fill=(232,247,247,255))
                draw.text((20,31),f'{number:02} / 10   {GEAR[clip["gear"]]}',font=small,fill=(136,231,211,255))
                hits = [e for e in clip['events'] if t>=e[0]+.06]
                if hits and t-hits[-1][0]<1.35:
                    text = f'+{len(hits)}   '+('HEADSHOT' if hits[-1][1] else 'KILL')
                    w = draw.textlength(text,font=bold)
                    draw.rounded_rectangle((610-w,12,630,39),radius=5,fill=(9,17,25,211))
                    draw.text((620-w,17),text,font=bold,fill=(136,247,212,255))
                video = av.VideoFrame.from_image(image)
                video.pts = (number-1)*FPS*LENGTH+j
                for packet in stream.encode(video):
                    output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)


def main(root, dest, extra=None):
    with ExitStack() as stack:
        times, offsets = timeline(stack.enter_context((root/'game.mjpg').open('rb')))
        if extra:
            later, records = timeline(stack.enter_context(extra.open('rb')))
            if later[0]>=times[-1] or later[0]<=times[0]:
                raise ValueError('expected overlapping capture clocks')
            split = bisect_left(times,later[0])
            times = np.concatenate((times[:split],later))
            offsets = offsets[:split]+records
        server = (root/'server.log').read_text()
        clips = select(times,server)
        print('Recorded frames',len(times),'median rate',round(1/np.median(np.diff(times)),1))
        print('Featured kills',sum(len(c['events']) for c in clips),flush=True)
        dest.with_suffix('.json').write_text(json.dumps(clips,indent=2))
        encode(times,offsets,clips,dest)
    with av.open(str(dest)) as output:
        frames = sum(1 for _ in output.decode(video=0))
        assert frames==FPS*LENGTH*N and output.duration==60_000_000
        print(frames,'frames,',output.duration/1e6,'seconds,',dest.stat().st_size,'bytes')
        assert dest.stat().st_size<20_000_000


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('dest',type=Path)
    parser.add_argument('--extra',type=Path)
    args = parser.parse_args()
    main(args.root,args.dest,args.extra)
