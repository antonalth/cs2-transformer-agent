"""First-person replays of the held-out Model 6.3 trials. See rl.sh roam_video."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import numpy as np
from PIL import Image, ImageDraw
import torch

from .handover_video import text
from .rl_video import writer, scoreboard
from .roam_eval import (ASSET, BUILD, LENGTH, WARM, WORK, Display, EMPTY, Execution,
                        GROUPS, Live, Renderer, StateArena, compile_bridge, load, planner,
                        read, rollout, start)
from .render import Replay
from .executor import relative


def deathmatch(root):
    """First match from the first seed, without selecting on score."""
    from .rl_dm_score import Capture
    from .route_dm import run, SEEDS

    args = argparse.Namespace(stage='roam_dm', arm='rank')
    record = Capture(60, 3, 0)
    archived = root/'matches_rank'
    filename = f'{SEEDS[0]}.npz'
    name = root.name+'_rank_dm'
    with TemporaryDirectory() as tmp:
        output = Path(tmp)/'replay'
        run(root, args, capture=record, video_dir=output)
        with np.load(archived/filename) as old, np.load(output/filename) as new:
            for field in old.files:
                np.testing.assert_array_equal(new[field], old[field], err_msg=field)
            print('Verified all archived arrays', old.files)
        record.save(output, dict(name=name, seeds=[SEEDS[0]], duration=60, level='normal',
                                 ffa=True, solo=True, players=24, source_label='Model 6.3 ranked  ·  cs2.c'))
    scoreboard(name, results=archived)


def human_view(env, bridge, name, reference, index):
    # Recover camera height from the original demo. Only this player is present.
    _, sha, tick, rnd, slot = name
    demo = Replay(Path('/archive/scenes')/index[sha])
    if demo.sha != sha:
        raise ValueError('incorrect demo')
    offset, = np.flatnonzero((demo.tick == tick) & (demo.round == rnd))
    pos = offset + WARM
    block = torch.from_numpy(demo.state[pos-1:pos+LENGTH, slot*9:slot*9+9].copy())
    torch.testing.assert_close(block[1:,:5], reference[:-1], atol=0, rtol=0)
    poses = torch.stack([block[:-1], block[1:]], 1).cuda()
    # Free roam uses a fixed field of view, including on the human route.
    poses[...,8] = 0
    return torch.cat([start(env, bridge, p, 6830)[1].cpu() for p in poses.split(env.n)])


CASES = ('human', 'mix', 'rank', 'joinSoft')


@torch.no_grad()
def replay(root, starts):
    torch.manual_seed(6319)
    ds = read(root, 'test')
    index = {x['sha']: x['file'] for x in json.loads(Path('/seven/index.json').read_text())}
    groups = {name: group for group, names in GROUPS.items() for name in names}
    packs = {case: load(root/f'test_{groups[case]}.pt') for case in CASES[1:]}
    ref = packs['mix']['human']
    n = len(ref)
    if any(not 1 <= x <= n for x in starts):
        raise ValueError(f'expected start numbers 1 to {n}')
    for pack in packs.values():
        if pack['names'] != ds['names'] or not torch.equal(ref, pack['human']):
            raise ValueError('mismatched demo order')
    result = {}
    bridge = compile_bridge()
    batch = 64
    with Renderer(BUILD/'libm6render.so', ASSET, 'de_dust2', batch, backend='optix') as r:
        env = StateArena(r, BUILD/'libm6sim.so')
        env.display = Display(r, WORK, mesh=True)
        env.check_state(6321)
        env.verify(6321)
        live = Live(env)
        for i in sorted({(x-1)//batch*batch for x in starts}):
            ids = torch.arange(i, i+batch, device='cuda').clamp_max(n-1)
            picked = [x-1 for x in starts if i <= x-1 < i+batch]
            lanes = torch.tensor([j-i for j in picked], device='cuda')
            saved = start(env, bridge, ds['init'][ids], 6830+i)
            size = min(n-i, batch)
            digest = hashlib.sha256(saved[0][:size].cpu().numpy().tobytes()).hexdigest()
            for j in picked:
                result[j+1] = {'human': (human_view(env, bridge, ds['names'][j], ref[j], index),
                                         ref[j], packs['mix']['keys'][j])}
            for case, pack in packs.items():
                if digest != pack['snapshots'][i//batch]:
                    raise ValueError('incorrect initial simulator snapshot')
                expected = pack['results'][case]
                trial = EMPTY[case]
                frames = torch.empty((LENGTH, len(picked), 240, 320, 3), dtype=torch.uint8, device='cuda')
                row = rollout(env, live, saved, trial, Execution(root, trial.executor),
                              planner(root, trial.plan), ds['h'][ids,:WARM], None, 63000+i,
                              capture=lambda t, rgb: frames[t].copy_(rgb[lanes]))
                for key, value in row.items():
                    torch.testing.assert_close(value[:size].cpu(), expected[key][i:i+size], atol=0, rtol=0)
                for k, j in enumerate(picked):
                    pose = torch.cat((ref[j,:1], expected['pose'][j]))
                    result[j+1][case] = frames[:,k].cpu(), pose, expected['keys'][j]
                print('Verified poses, controls and ticks', i, case)
    return result


TITLES = ('Human route', '6.2 baseline', '6.3 ranked', '6.3 soft handoff')
COLORS = ('#faf2df', '#f4ab68', '#62e1ca', '#aeaeff')
BG, DIM, LINE = '#0d141d', '#a8bbce', '#293846'


def stats(data):
    _, pose, keys = data
    path = relative(pose[:1], pose)[:,[1,0,3]].numpy()
    path[:,1] *= -1
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path[:,:2],axis=0),axis=-1))]
    a = keys.numpy()
    back = (a[2:] == a[:-2]).all(1) & (a[1:-1] != a[:-2]).any(1)
    back &= (a[:-2] != 3).all(1) & (a[1:-1] != 3).all(1) & (a[2:] != 3).all(1)
    return path, distance, np.r_[0, 0, back.cumsum()]


def comparison(views, number, order, count):
    measurements = [stats(views[k]) for k in CASES]
    pts = np.stack([m[0][:,:2] for m in measurements])
    lo, hi = pts.min((0,1)), pts.max((0,1))
    scale = 258 / max(384, (hi-lo).max())
    coord = ((pts-(lo+hi)/2)*scale+[1100,334]).round().astype(int).tolist()
    bg = Image.new('RGB', (1280,800), BG)
    d = ImageDraw.Draw(bg)
    text(d, 948, 37, 'DUST II    /    FREE ROAM', 16, COLORS[2], True)
    text(d, 948, 87, f'Start {number}', 34, bold=True)
    text(d, 1252, 87, f'{order} of {count}', 17, DIM, anchor='rm')
    text(d, 1252, 139, '20 seconds', 16, DIM, anchor='rm')
    d.rectangle((948,164,1252,167), LINE)
    d.rounded_rectangle((948,189,1252,479), 10, '#141f2b')
    for axis in (0,1):
        for v in range(coord[0][0][axis]%48,1280,48):
            if axis == 0 and 948 < v < 1252:
                d.line((v,196,v,472), LINE)
            if axis == 1 and 189 < v < 479:
                d.line((955,v,1245,v), LINE)
    text(d, 948, 510, 'Route', 15, DIM)
    text(d, 1150, 510, 'Units', 15, DIM, anchor='rm')
    text(d, 1252, 510, 'Reversals', 15, DIM, anchor='rm')
    for j, (name,c) in enumerate(zip(TITLES,COLORS)):
        x, y = 16+(j%2)*462, 34+(j//2)*390
        text(d,x,y,name,21,c,True)
        d.line((948,529+40*j,1252,529+40*j),LINE)
        text(d,948,549+j*40,name,15,c,True)
    text(d,948,713,'Reversals count a one-frame change',14,DIM)
    text(d,948,733,'followed by an immediate return.',14,DIM)
    text(d,948,771,'cs2.c    /    16 Hz    /    real time',15,COLORS[2],True)
    for t in range(LENGTH):
        page = bg.copy()
        draw = ImageDraw.Draw(page)
        text(draw,948,139,f'{(t+1)/16:05.2f} s',20,bold=True)
        draw.rectangle((948,164,948+304*(t+1)/LENGTH,167),COLORS[2])
        for j,(k,c) in enumerate(zip(CASES,COLORS)):
            frames, _, keys = views[k]
            x,y = 16+(j%2)*462, 34+(j//2)*390
            side, forward = keys[t].tolist()
            for b, (key, active) in enumerate(zip('WASD', [forward==1,side==1,forward==2,side==2])):
                xx = x+338+b*28
                draw.rounded_rectangle((xx,y-12,xx+24,y+12),4, c if active else LINE)
                text(draw,xx+12,y,key,14,BG if active else DIM,True,'mm')
            page.paste(Image.fromarray(frames[t].numpy()).resize((448,336), Image.Resampling.BICUBIC),(x,y+24))
            _,dist,back = measurements[j]
            text(draw,1150,549+40*j,f'{dist[t+1]:,.0f}',16,anchor='rm')
            text(draw,1252,549+40*j,str(back[t]),16,anchor='rm')
            draw.line([tuple(p) for p in coord[j][:t+2]],c,width=3)
            u,v = coord[j][t+1]
            draw.ellipse((u-5,v-5,u+5,v+5),c,outline=BG)
        u,v = coord[0][0]
        draw.ellipse((u-5,v-5,u+5,v+5),BG,outline='white',width=2)
        yield page


def export(root, starts, samples):
    dest = root.parent/'video'/root.name
    dest.mkdir(exist_ok=True, parents=True)
    movie = dest/'routes.mp4'
    pov = dest/'rank-pov.mp4'
    with writer(movie,(1280,800),crf=23) as show, writer(pov,(320,240),crf=16) as direct:
        for i,num in enumerate(starts):
            for t,frame in enumerate(comparison(samples[num],num,i+1,len(starts))):
                show(frame)
                direct(Image.fromarray(samples[num]['rank'][0][t].numpy()))
                if t == 232:
                    frame.save(dest/f'start-{num}.png')
            print('Encoded start', num)
    for path in (movie,pov):
        with av.open(str(path)) as clip:
            if clip.streams.video[0].average_rate != 16 or sum(1 for _ in clip.decode(video=0)) != LENGTH*len(starts):
                raise ValueError('incomplete replay')
        print('Verified',path,path.stat().st_size)
    (dest/'starts.json').write_text(json.dumps(starts))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--dm', action='store_true')
    parser.add_argument('--starts', type=int, nargs='+', default=[23, 18, 54])
    args = parser.parse_args()
    if not args.name.isidentifier() or len(set(args.starts)) != len(args.starts):
        parser.error('expected a run name and distinct starts')
    root = Path('/out')/args.name
    torch.set_float32_matmul_precision('high')
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.dm:
            deathmatch(root)
        else:
            samples = replay(root, args.starts)
            export(root, args.starts, samples)
