"""Blind review reel. Same four clock intervals per client, irrespective of score."""
import argparse
from contextlib import ExitStack
import io
import json
from pathlib import Path
import re

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from highlights import timeline

FPS = 30
CLIP = 15
STARTS = (35, 205, 375, 545)
W, H, BAR = 640, 480, 32


def sample(root, stack):
    times, offsets = timeline(stack.enter_context((root/'game.mjpg').open('rb')))
    start = re.search(r'\[Arena\] Match \d+ start (\d+) 0', (root/'server.log').read_text())
    ts = times-int(start[1])/1000
    if ts[0]>STARTS[0] or ts[-1]<STARTS[-1]+CLIP:
        raise ValueError(f'{root.name} has incomplete footage')
    seconds = (np.array(STARTS)[:,None]+np.arange(CLIP*FPS)/FPS).ravel()
    right = ts.searchsorted(seconds).clip(1,len(ts)-1)
    ids = right-(ts[right]-seconds>seconds-ts[right-1]).astype(int)
    ids[np.abs(ts[ids]-seconds)>.08] = -1
    present = (ids>=0).reshape(len(STARTS),-1).mean(1)
    if min(present)<.45:
        raise ValueError(f'{root.name} has too little gameplay for this selection')
    return ids, offsets, present.tolist()


def tile(offsets, ix):
    if ix<0:
        return None
    src, pos, size = offsets[ix]
    src.seek(pos)
    image = Image.open(io.BytesIO(src.read(size))).convert('RGB')
    if image.size!=(W,H):
        raise ValueError('unexpected image dimensions')
    return image


def encode(dest, views):
    label = ImageFont.truetype('/fonts/DejaVuSans-Bold.ttf',16)
    text = ImageFont.truetype('/fonts/DejaVuSans.ttf',15)
    with av.open(str(dest),'w',options={'movflags':'+faststart'}) as out:
        stream = out.add_stream('libx264',rate=FPS)
        stream.width,stream.height,stream.pix_fmt = W*2,(H+BAR)*2,'yuv420p'
        stream.options = dict(crf='20',maxrate='2380k',bufsize='3100k',
                              g='60',preset='fast',threads='6')
        for j in range(len(STARTS)*CLIP*FPS):
            block = j//(FPS*CLIP)
            clock = STARTS[block]+(j//FPS)%CLIP
            image = Image.new('RGB',(W*2,(H+BAR)*2),'#10181f')
            draw = ImageDraw.Draw(image)
            for i, (indices, offsets, _) in enumerate(views):
                x,y = i%2*W, i//2*(H+BAR)
                frame = tile(offsets,indices[j])
                if frame is None:
                    draw.text((x+W//2,y+BAR+H//2),'View paused',font=text,anchor='mm',fill='#acbbc6')
                else:
                    image.paste(frame,(x,y+BAR))
                draw.rectangle((x,y,x+4,y+BAR-1),fill='#64d4bf')
                draw.text((x+16,y+16),f'POV  {i+1}',font=label,anchor='lm',fill='#f2f7fb')
                draw.text((x+W-16,y+16),f'Dust II   /   {clock//60:02}:{clock%60:02} elapsed',
                          font=text,anchor='rm',fill='#b5c5ce')
                draw.rectangle((x,y+BAR-2,x+int(W*(j%(FPS*CLIP))/(FPS*CLIP)),y+BAR-1),fill='#64d4bf')
            video = av.VideoFrame.from_image(image)
            video.pts = j
            for packet in stream.encode(video):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


def main(root, names, dest, dry=False):
    if len(set(names))!=4 or not all(n.isidentifier() for n in names):
        raise ValueError('expected four different runs')
    order = np.random.default_rng(135).permutation(names).tolist()
    with ExitStack() as stack:
        views = [sample(root/name,stack) for name in order]
        info = dict(order=order,start_seconds=STARTS,length=CLIP,coverage=[v[-1] for v in views])
        print(info,flush=True)
        if dry:
            return
        encode(dest,views)
    with av.open(str(dest)) as out:
        frames = sum(1 for _ in out.decode(video=0))
        assert frames==len(STARTS)*CLIP*FPS and out.duration==60_000_000
    info['bytes'] = dest.stat().st_size
    print(frames,'frames,',info['bytes'],'bytes')
    dest.with_suffix('.json').write_text(json.dumps(info,indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('names',nargs=4)
    parser.add_argument('--dry',action='store_true')
    parser.add_argument('--dest',type=Path,default=Path('/media/human-review.mp4'))
    args = parser.parse_args()
    main(Path('/results'),args.names,args.dest,args.dry)
