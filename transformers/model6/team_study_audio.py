"""Test causal policy decisions with the same rendered frames and alternative soundtracks."""
import gc
import json
import random

import numpy as np
import torch

from . import quick_team as qt
from . import squad69_stream as feed
from .team_study import ROOT,T
from .team_study_net import build
from .sound_recorded import pack,recorded_clips
from .sound_events import inventory,Scene,parse

AUDIO = ROOT/'wav'


@torch.no_grad()
def prepare(rank):
    from demoparser2 import DemoParser
    from .sound_fit import params
    from .sound_cues import version
    AUDIO.mkdir(exist_ok=True,parents=True)
    games = [g for g in inventory('test',20) if g[0]['map']=='de_dust2']
    roads = json.loads((feed.ROOT/'index.json').read_bytes())['roads']
    with feed.Renderer(feed.TEAM_BUILD/'libeval.so',feed.ASSET,'de_dust2',T*5,backend='optix') as renderer:
        on = feed.Online(feed.Frozen(),roads,renderer)
        on.switch('de_dust2')
        try:
            for i in range(rank,len(games),4):
                game = games[i]
                key = game[0]['demo']
                if version() and key in params(version())[2]:
                    raise ValueError('recording was in audio correction training')
                if (AUDIO/f'{key}.json').exists():
                    continue
                sounds = parse(DemoParser('/ds/demos/'+key+'.dem'),enriched=True)
                rng = random.Random(1955+i)
                pool = []
                for j,item in enumerate(recorded_clips(game,T)):
                    # Uniform reservoir over valid synchronized clips in each game.
                    if j<16:
                        pool.append(item)
                    else:
                        m = rng.randrange(j+1)
                        if m<16:
                            pool[m] = item
                for j,(source,clip,pcm) in enumerate(pool):
                    data = on.human(pack(source,clip,pcm))
                    h = qt.pack(data,data[-1])
                    synth = Scene('de_dust2',seed=7100+i*16+j).replay(source[0],clip,source[3],table=sounds)
                    assert synth.shape==pcm.shape and np.isfinite(synth).all()
                    qt.store(AUDIO/f'{key}_{j:02d}.pt',dict(h=h,synth=torch.from_numpy(synth),clip=clip))
                print('matched',key,len(pool),flush=True)
                (AUDIO/f'{key}.json').write_text(json.dumps(dict(clips=len(pool))))
                del pool
                gc.collect()
        finally:
            on.close()


def human(row):
    h = row['h']
    d = {k:h[k].cuda()[None] for k in ('live','fresh','action','ticks')}
    idx = h['idx'].cuda()
    for k in ('rgb','patches','pcm','motion','flow'):
        x = h[k].cuda()
        d[k] = x.new_zeros(5*T,*x.shape[1:]).index_copy_(0,idx,x)
    x = row['synth'].cuda()
    return d,x.new_zeros(5*T,*x.shape[1:]).index_copy_(0,idx,x)


@torch.no_grad()
def score(rank,args):
    tag = args.arms[rank]
    folder = ROOT/args.name/tag
    net = build(tag,args.seed)
    ck = torch.load(folder/f'step{args.steps}.pt',map_location='cpu',weights_only=True,mmap=True)
    net.load_state_dict(ck['net'])
    del ck
    net = net.cuda().eval()
    samples = []
    for path in sorted(AUDIO.glob('*.pt')):
        d,synth = human(torch.load(path,weights_only=True,map_location='cpu',mmap=True))
        pcm = d['pcm']
        a = d['action']
        valid = d['ticks']>0
        ok = valid[...,None] & (a[...,2:4]<3).all(-1)
        fire = a[...,9]>0
        ref = None
        for label,sound in [('recorded',pcm),('synthetic',synth),('silent',torch.zeros_like(pcm)),
                            ('ears',pcm.flip(1)),('mono',pcm.mean(1,keepdim=True).expand_as(pcm))]:
            d['pcm'] = sound
            with torch.autocast('cuda',dtype=torch.bfloat16):
                p = qt.predict(net,d)[0]
            moves = torch.stack([p[...,2:5].argmax(-1),p[...,5:8].argmax(-1)],-1)
            if ref is None:
                ref = p,moves
            turn = p[...,:2].sum(-2)
            dist = (turn-a[...,:2].sum(-2)).norm(dim=-1)
            delta = (turn-ref[0][...,:2].sum(-2)).norm(dim=-1)
            valid_ticks = valid[...,None].expand_as(fire)
            raw = dict(decisions=valid.sum(),ticks=ok.sum(),mouse_err=dist[valid].sum(),
                       flip=((moves!=ref[1]).any(-1)&ok).sum(),turn_delta=delta[valid].sum(),
                       move=((moves==a[...,2:4]).all(-1)&ok).sum(),fire_ticks=(fire&valid_ticks).sum(),
                       prob=p[...,13].sigmoid()[fire&valid_ticks].sum(),
                       fire_bce=torch.nn.functional.binary_cross_entropy_with_logits(
                           p[...,13][valid_ticks],fire[valid_ticks].float(),reduction='sum'))
            vals = torch.stack(list(raw.values())).tolist()
            samples.append(dict(key=path.stem,mode=label,**dict(zip(raw,vals))))
    assert samples
    output = dict(clips=len(samples)//5,matches=len({s['key'].split('_')[0] for s in samples}))
    for mode in ('recorded','synthetic','silent','ears','mono'):
        r = [u for u in samples if u['mode']==mode]
        sums = {k:sum(v[k] for v in r) for k in raw}
        n = sums['decisions']
        output[mode] = dict(decisions=n,ticks=sums['ticks'],fire_ticks=sums['fire_ticks'],
                            mouse=sums['mouse_err']/n,move=sums['move']/sums['ticks'],
                            key_flip=sums['flip']/sums['ticks'],turn_delta=sums['turn_delta']/n,
                            fire_prob=sums['prob']/max(1,sums['fire_ticks']),fire_bce=sums['fire_bce']/(4*n))
    (folder/f'recorded{args.steps}.json').write_text(json.dumps(dict(metrics=output,rows=samples),allow_nan=False))
    print(tag,output,flush=True)


def run(rank,args):
    if args.stage=='recorded':
        prepare(rank)
    elif rank<len(args.arms):
        score(rank,args)
