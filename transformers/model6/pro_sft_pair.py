"""Cross-checkpoint comparison on the C-first FFA panel and standard PPO TDM panel."""
import gc
import json
import time

import numpy as np
import torch

from .pro_combat import observer
from .pro_sft import BASE,ROOT,parent,peak,p
from .pro_sft_eval import BATCH,SEEDS
from .pro_sft_fit import install

OLD = BASE/'paired'
ARMS = ('original23','sft23','sft10')


def profile(root):
    a,b = (json.loads((d/'C.json').read_text()) for d in (OLD,root))
    for k in ('direct','weighted','seed','train','dev','batch','steps_per_phase'):
        assert a[k]==b[k],k
    assert a['direct'] and not a['weighted'] and a['parent']['step']==326 and b['parent']['step']==730
    first,new = a['metrics'][0],b['metrics'][0]
    for k in ('draws','distinct','sample_hash','reward','fire'):
        assert first[k]==new[k],k
    assert first['draws']==1024000 and first['distinct']==68018 and len(b['metrics'])==1
    return dict(sft10=first['digest'],sft23=new['digest'],original23=b['parent']['sha256'])


def start(mode,rank):
    if mode=='ffa':
        return SEEDS[rank],BATCH,OLD/'matches'/f'C_first-{rank}.npz'
    assert mode=='tdm'
    return 19380000+100*(105+rank),6,ROOT/'benchmarks/step730/sticky50'/f'tdm-{rank}.npz'


def record_game(env,eye,net,hud,mode,seed,smoke):
    read = observer(env)
    rows = []
    def record(u,aux):
        view = read(env.ids().int().contiguous())
        obj = view[:,1:1+env.participants]
        if mode=='tdm':
            obj.masked_fill_(obj[...,5:6]>0,0.)
        obj[...,7] = env.match_totals[...,1].repeat_interleave(env.seats,dim=0)
        rows.append((view,u.clone(),peak(net,aux)[:,[0,1,3]]))
    trace,initial,_ = p.collect(env,eye,net,None,hud,mode,seed,smoke,evaluate=True,
                                sticky50=True,observer=record)
    truth,actions,det = (torch.stack(v,1).cpu().numpy() for v in zip(*rows,strict=True))
    t = trace.flatten(0,1).cpu().numpy()
    np.testing.assert_array_equal((truth[:,:,1:,2]>0).any(-1),t[...,7]>0)
    np.testing.assert_array_equal(actions[...,9].max(-1)>0,t[...,18]>0)
    data = dict(initial=initial.cpu().numpy(),trace=t,truth=truth,actions=actions,det=det,
                match_scores=env.match_totals[...,0].cpu().numpy(),ids=env.ids().cpu().numpy())
    assert all(np.isfinite(v).all() for v in data.values())
    return data


@torch.no_grad()
def evaluate(args,root):
    signatures = profile(root)
    folder = root/'matches'
    folder.mkdir(exist_ok=True,parents=True)
    bank = p.feed.load_scenes()
    vision = p.feed.encoder(p.feed.VISION)
    hud = p.feed.TeamHUD('cuda')
    with p.feed.Renderer(p.feed.TEAM_BUILD/'libeval.so',p.feed.ASSET,'de_dust2',30,backend='optix') as r:
        # Reuse the archived 10M+C FFA commands and run both new policies on its exact starts.
        for mode in ('ffa','tdm'):
            seed,n,ref = start(mode,args.rank)
            with np.load(ref) as f:
                assert f['seed']==seed
                if mode=='ffa':
                    assert f['signature']==signatures['sft10'] and f['controller']=='C_first'
                initial,reference = f['initial'],f['trace']
            arms = ARMS[:2] if mode=='ffa' else ARMS
            for arm in (arms[:1] if args.smoke else arms):
                path = folder/f'{mode}-{arm}-{args.rank}.npz'
                if path.exists() and not args.smoke:
                    with np.load(path) as a:
                        assert a['seed']==seed and a['controller']==arm and a['signature']==signatures[arm]
                        np.testing.assert_array_equal(a['initial'],initial)
                    continue
                print('starting',mode,arm,seed,flush=True)
                begin = time.monotonic()
                net,meta = parent(326 if arm=='sft10' else 730)
                if arm!='original23':
                    install(net,(OLD if arm=='sft10' else root)/'C-1.pt',meta)
                net.cuda().eval()
                env = p.worlds(r,bank,mode,n)
                eye = p.SharedCamera(env,net,vision)
                try:
                    torch.cuda.empty_cache()
                    data = record_game(env,eye,net,hud,mode,seed,args.smoke)
                finally:
                    eye.close()
                    if hasattr(net,'current'):
                        del net.current
                np.testing.assert_array_equal(data['initial'],initial)
                trace = data['trace']
                if mode=='tdm' and arm=='original23':
                    orig = reference.reshape(env.n,960,19)[:,:trace.shape[1]]
                    print('archived TDM identical POVs',int((trace==orig).all((1,2)).sum()),'of',env.n,flush=True)
                if not args.smoke:
                    with path.with_suffix('.tmp').open('wb') as f:
                        np.savez_compressed(f,seed=seed,controller=arm,signature=signatures[arm],**data)
                    path.with_suffix('.tmp').replace(path)
                print(mode,arm,seed,'kills/deaths',trace[...,10:12].sum((0,1)),
                      'peak GB',round(torch.cuda.max_memory_reserved()/1e9,2),
                      'seconds',round(time.monotonic()-begin,1),flush=True)
                del eye,env,net,data
                gc.collect()
                torch.cuda.empty_cache()
