"""Encode matched RGB streams without temporal interpolation. The sidebar is for viewers."""
import argparse
from functools import lru_cache
import math
from pathlib import Path
import wave

import numpy as np
from PIL import Image,ImageDraw,ImageFilter

from .handover_video import text
from .rl_video import writer,timer

ROOT=Path('/out/squad7/study19/pro19/null_xy_deep/ppo_combat913/recordings')
BG,BOX,LINE,TEXT,DIM,MINT,ORANGE=('#0c121b','#141f2b','#243648','#f6f7fa','#a8bcd0','#64edc4','#ffb374')
TITLES=dict(ffa='Free-for-all',tdm='Team deathmatch',full='5v5 round',late='Late round')


def coords(xy,size):
    return (xy*np.array([1,-1])+[2500,3330])*(size/4700)


@lru_cache(maxsize=2)
def radar(size):
    # Background is a position density from human demos. No opponent data.
    with np.load('/out/team_priors.npz') as data:
        players=data['scene'][...,:90].reshape(-1,9)
    xy=coords(players[players[:,7]>0,:2],size)
    occ=np.histogram2d(*xy.T,bins=size,range=((0,size),(0,size)))[0].T
    mask=Image.fromarray(((occ>0)*255).astype('uint8')).filter(ImageFilter.MaxFilter(5))
    mask=mask.filter(ImageFilter.GaussianBlur(1.2))
    return Image.composite(Image.new('RGB',(size,size),'#354a5c'),Image.new('RGB',(size,size),BOX),mask)


def view(rgb,t,a,i,seat,mode,seen,number):
    frame=Image.new('RGB',(1280,720),BG)
    frame.paste(Image.fromarray(rgb[i,seat]).resize((960,720),Image.Resampling.BICUBIC))
    d=ImageDraw.Draw(frame)
    def label(x,y,msg,sz=15,color=TEXT,align='lm'):
        text(d,x,y,msg,sz,color,True,align)
    x,r=980,1260
    team=t.shape[1]==5
    tag='CT' if t[i,seat,16]==1 else 'T'
    label(x,26,'DUST II    /    CS2.C',14,MINT)
    label(r,26,f'{seen/1e6:.2f}M',15,DIM,'rm')
    label(x,60,TITLES[mode],25)
    if number:
        label(r,60,number,16,MINT,'rm')
    label(x,91,f'{tag}   /   POV {seat+1}' if team else '24 PLAYERS',14,DIM)
    label(r,91,f'{timer(i/16)}  /  {timer(round(len(t)/16))}',15,TEXT,'rm')
    d.rectangle((x,109,r,111),LINE)
    d.rectangle((x,109,x+int((r-x)*(i+1)/len(t)),111),MINT)
    # Results are released after a decision. Show the terminal counts on the last frame.
    end=i+int(i==len(t)-1)
    history=t[:end,seat]
    for j,(k,title) in enumerate([(10,'KILLS'),(11,'DEATHS'),(8,'DAMAGE')]):
        left=x+98*j
        accent=ORANGE if k==11 else MINT
        label(left,139,str(int(history[:,k].sum())),25,accent if history[-10:,k].any() else TEXT)
        label(left,165,title,12,DIM)
    side,forward=a[i,seat,0,2:4]
    down=(forward==1,side==1,forward==2,side==2,a[i,seat,:,9].any())
    for j,key in enumerate(('W','A','S','D','FIRE')):
        left=x+52*j
        right=left+44 if j<4 else r
        on=down[j] and t[i,seat,12]>0
        d.rounded_rectangle((left,186,right,219),5,(ORANGE if j==4 else MINT) if on else LINE)
        label((left+right)//2,202,key,15,BG if on else DIM,'mm')
    recent=history[-10:]
    event=('RESPAWN' if recent[:,11].any() and mode in ('ffa','tdm') else
           'KILL' if recent[:,10].any() else 'DAMAGE' if recent[:,8].any() else
           'HIT TAKEN' if recent[:,9].any() else 'LIVE')
    if i==len(t)-1 and mode in ('full','late'):
        event='WIN' if t[:,0,14].sum()>0 else 'LOSS'
    label(x,243,event,14,MINT if event in ('LIVE','KILL','WIN') else ORANGE)
    if team:
        k,deaths=t[:end,:,[10,11]].sum((0,1))
        label(r,243,f'TEAM    {k:.0f} K    {deaths:.0f} D',14,DIM,'rm')
    else:
        label(r,243,'SOLO    /    16 Hz',14,DIM,'rm')
    size=206 if team else 280
    top=265
    left=1120-size//2
    d.rectangle((x,top,r,top+size),BOX)
    frame.paste(radar(size),(left,top))
    pts=coords(t[max(0,i-127):i+1,:,:2],size)+[left,top]
    trail=t[max(0,i-127):i+1]
    for j in [s for s in range(t.shape[1]) if s!=seat]+[seat]:
        if t[i,j,12]<=0:
            continue
        cut=np.flatnonzero((trail[:,j,17]>0)|(trail[:,j,12]==0))
        path=pts[cut[-1] if len(cut) else 0:,j]
        color=MINT if j==seat else '#83a7c7'
        if len(path)>1:
            d.line([tuple(pt) for pt in path],fill=color,width=3 if j==seat else 1)
        u,v=path[-1]
        if j==seat:
            yaw=-math.radians(t[i,j,3])
            d.polygon([(u+rad*math.cos(yaw+angle),v+rad*math.sin(yaw+angle))
                       for rad,angle in [(10,0),(7,2.4),(7,-2.4)]],MINT,outline=BG)
        else:
            d.ellipse((u-3,v-3,u+3,v+3),TEXT)
    if team:
        for j,s in enumerate(k for k in range(t.shape[1]) if k!=seat):
            l=x+(j%2)*144
            y=482+(j//2)*110
            if t[i,s,12]>0:
                frame.paste(Image.fromarray(rgb[i,s]).resize((136,102),Image.Resampling.BILINEAR),(l,y))
            else:
                d.rectangle((l,y,l+135,y+101),BOX)
                label(l+68,y+51,'OUT',13,DIM,'mm')
            d.rectangle((l,y,l+24,y+18),BG)
            label(l+12,y+9,f'P{s+1}',11,TEXT,'mm')
    else:
        label(x,571,'CAMERA TURN',13,DIM)
        turn=np.linalg.norm((np.diff(trail[:,seat,3:5],axis=0)+180)%360-180,axis=1)
        turn[trail[1:,seat,17]>0]=0
        label(r,571,f'{turn[-1] if len(turn) else 0:.1f}°',18,TEXT,'rm')
        d.rectangle((x,592,r,671),BOX)
        for z,h in enumerate(turn[::-1]):
            px=r-z*2.18
            d.line((px,670,px,670-min(76,h*2.5)),fill=ORANGE if h>20 else MINT,width=2)
        label(x,693,'LAST 8 S',12,DIM)
        label(r,693,'OVER 20°',12,ORANGE,'rm')
    return frame


COLORS=('#57dfbd','#8cb7ff','#fbc369','#e09dff','#ff868e')


def grid_view(rgb,t,a,i,seat,mode,seen,number):
    """Five equal 4:3 feeds, fixed seats and a time-aligned team overview."""
    frame=Image.new('RGB',(1920,1024),BG)
    d=ImageDraw.Draw(frame)
    def label(x,y,msg,sz=17,color=TEXT,align='lm'):
        text(d,x,y,msg,sz,color,True,align)
    end=i+int(i==len(t)-1)
    totals=t[:end,:,8:12].sum(0)
    alive=t[i,:,12]>0
    for j,color in enumerate(COLORS):
        x,y=640*(j%3),512*(j//3)
        d.rectangle((x,y,x+639,y+31),BG)
        d.rectangle((x,y,x+6,y+31),color)
        label(x+18,y+16,f'P{j+1}',20,color)
        k,deaths=totals[j,2:]
        label(x+70,y+16,f'{k:.0f} K    {deaths:.0f} D',16)
        label(x+178,y+16,f'{totals[j,0]:.0f} DMG',15,DIM)
        if not alive[j]:
            d.rectangle((x,y+32,x+639,y+511),BOX)
            label(x+320,y+272,f'P{j+1}    /    OUT',26,DIM,'mm')
            continue
        image=Image.fromarray(rgb[i,j])
        frame.paste(image.resize((640,480),Image.Resampling.BICUBIC),(x,y+32))
        if j==seat:
            label(x+318,y+16,'AUDIO',14,color)
        side,fwd=a[i,j,0,2:4]
        pressed=(fwd==1,side==1,fwd==2,side==2,a[i,j,:,9].any())
        for n,key in enumerate(('W','A','S','D','FIRE')):
            l=x+422+n*36
            width=59 if n==4 else 30
            ink=ORANGE if n==4 else color
            d.rounded_rectangle((l,y+4,l+width,y+27),4,ink if pressed[n] else LINE)
            label(l+width//2,y+16,key,14,BG if pressed[n] else DIM,'mm')
    x,y=1280,512
    tag='CT' if t[i,seat,16]==1 else 'T'
    label(x+18,y+22,f'DUST II   /   {TITLES[mode].upper()}   /   {tag}   {number}',18,MINT)
    label(x+620,y+22,f'MODEL 7   ·   {seen/1e6:.2f}M',15,DIM,'rm')
    d.rectangle((x+18,y+43,x+621,y+45),LINE)
    d.rectangle((x+18,y+43,x+18+int(603*(i+1)/len(t)),y+45),MINT)
    size=414
    left,top=x+14,y+60
    frame.paste(radar(size),(left,top))
    trail=t[max(0,i-127):i+1]
    paths=coords(trail[:,:,:2],size)+[left,top]
    for j,color in enumerate(COLORS):
        if not alive[j]:
            continue
        cut=np.flatnonzero((trail[:,j,17]>0)|(trail[:,j,12]==0))
        path=paths[cut[-1] if len(cut) else 0:,j]
        if len(path)>1:
            d.line([tuple(p) for p in path],fill=color,width=3)
        u,v=path[-1]
        yaw=-math.radians(t[i,j,3])
        d.polygon([(u+r*math.cos(yaw+theta),v+r*math.sin(yaw+theta))
                   for r,theta in ((20,0),(9,2),(9,-2))],color,outline=BG)
        d.ellipse((u-10,v-10,u+10,v+10),color,outline=BG)
        label(u,v,str(j+1),14,BG,'mm')
    label(left,y+492,'TEAM PATHS    /    LAST 8 SECONDS',14,DIM)
    label(x+619,y+492,f'AUDIO    P{seat+1}',15,COLORS[seat],'rm')
    l=x+454
    label(l,y+81,timer(i/16),34)
    label(l,y+118,f'OF   {timer(round(len(t)/16))}',15,DIM)
    for n,(name,value) in enumerate((('ALIVE',f'{alive.sum()} / 5'),('KILLS',totals[:,2].sum()),
                                     ('DEATHS',totals[:,3].sum()),('DAMAGE',totals[:,0].sum()))):
        label(l,y+171+n*74,name,14,DIM)
        label(l,y+203+n*74,value if n==0 else str(int(value)),26)
    return frame


def encode(root,name,clips,preview,grid=False):
    audio=[]
    size=(1920,1024) if grid else (1280,720)
    render=grid_view if grid else view
    with writer(root/f'{name}.mp4',size,crf=22 if grid else 20) as append:
        for j,clip in enumerate(clips):
            folder,*seats=clip.split('/')
            rgb=np.load(root/folder/'rgb.npy',mmap_mode='r')
            with np.load(root/folder/'input.npz') as inputs:
                t,a,pcm,seen=(inputs[k] for k in ('trace','actions','audio','seen'))
            assert len(t)==len(rgb) and np.isfinite(t).all()
            if grid:
                if t.shape[1]!=5:
                    raise ValueError('Grid display requires a five-seat recording')
                seats=[*seats,*range(5)]
            mode=folder.partition('-')[0]
            number=f'{j+1} / {len(clips)}' if len(clips)>1 else ''
            for i in ([min(len(t)-1,70)] if preview else range(len(t))):
                s=next(int(s) for s in seats if t[i,int(s),12]>0)
                im=render(rgb,t,a,i,s,mode,seen,number)
                if preview:
                    im.save(root/f'{name}-{j}.png')
                else:
                    append(im)
                    audio.append(pcm[i,s].T)
    if not preview:
        with wave.open(str(root/f'{name}.wav'),'wb') as f:
            f.setparams((2,2,24000,0,'NONE',''))
            f.writeframes((np.concatenate(audio).clip(-1,1)*32767).astype('<i2').tobytes())
        print(name,len(audio),'frames',len(audio)/16,'seconds',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step',type=int)
    parser.add_argument('name')
    parser.add_argument('clips',nargs='+',help='mode-rank-world/seat[/fallback seat]')
    parser.add_argument('--preview',action='store_true')
    parser.add_argument('--grid',action='store_true',help='show all five seats, using the requested seat for stereo')
    args=parser.parse_args()
    if not args.name.isidentifier():
        parser.error('expected a simple output name')
    encode(ROOT/str(args.step),args.name,args.clips,args.preview,args.grid)
