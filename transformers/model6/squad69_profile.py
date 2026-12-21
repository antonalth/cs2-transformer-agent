"""Separate full-clip training costs and measure larger joint transformers on one GPU."""
from dataclasses import replace
import json
from types import SimpleNamespace
import torch
from torch import nn
from .policy import Block
from .squad66 import TeamMemory
from .squad69 import Model
from .squad69_eval import timing
from .squad69_long import visual
from .squad69_stream import (ASSET,TEAM_BUILD,Renderer,Online,Frozen,NATIVE,load_replay,read_clip,RENDER)


def planner(width,depth):
    net = TeamMemory()
    cfg = net.config = replace(net.config,width=width,layers=depth,ff=3*width)
    net.status = nn.Embedding(3,width)
    net.norm = nn.LayerNorm(width)
    net.layers = nn.ModuleList(Block(cfg) for _ in range(depth))
    net.freq = 10000**(-torch.arange(0,cfg.dim,2).float()/cfg.dim)
    return net.cuda()


def profile_planner(width,depth):
    net = planner(width,depth)
    x = torch.randn(1,5,120,width,device='cuda')
    alive = torch.ones(1,5,120,device='cuda',dtype=torch.bool)
    reset = ~alive
    def step():
        net.zero_grad(set_to_none=True)
        net(x,alive,reset,True).square().mean().backward()
    train = timing(step,1,16)
    with torch.no_grad():
        cache = net.cache(1)
        net(x[:,:,:119],alive[:,:,:119],reset[:,:,:119],True,cache)
        update = timing(lambda:net(x[:,:,-1:],alive[:,:,-1:],reset[:,:,-1:],True,cache,119),1,32)
    return dict(width=width,depth=depth,params=sum(p.numel() for p in net.parameters()),
                fwd_bwd_ms=train['median'],refresh_ms=update['median'])


def scale_test(root,rank):
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    def measure(width,depth):
        torch.cuda.reset_peak_memory_stats()
        net = planner(width,depth)
        runner = DDP(net,device_ids=[rank],gradient_as_bucket_view=True)
        opt = torch.optim.AdamW(net.parameters(),lr=1e-5,fused=True)
        x = torch.randn(1,5,120,width,device='cuda')
        alive = torch.ones(1,5,120,device='cuda',dtype=torch.bool)
        reset = ~alive
        def step():
            opt.zero_grad(set_to_none=True)
            y = runner(x,alive,reset,True)
            y.abs().mean().backward()
            opt.step()
        dist.barrier()
        data = dict(params=sum(p.numel() for p in net.parameters()),step=timing(step,1,16),
                    train_peak_gb=torch.cuda.max_memory_allocated()/1e9)
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for n in (1,4,20):
                cache = net.cache(n)
                cache.zero_()
                a = alive[:,:,-1:].expand(n,-1,-1)
                b = ~a
                z = x[:,:,-1:].expand(n,-1,-1,-1).contiguous()
                data[f'refresh{n}'] = timing(lambda:net(z,a,b,True,cache,119),n,24)
                data[f'cache{n}_gb'] = cache.numel()*cache.element_size()/1e9
                del cache
        print('SCALE',rank,data,flush=True)
        return data
    results = [measure(w,d) for w,d in [(256,4),(512,8),(768,12),(1024,15)]]
    (root/f'scale{rank}.json').write_text(json.dumps(results,indent=2))


def run(root,rank,rows,roads):
    # Profile identical Dust II inputs on each device. Use FP32 as in the actual planner.
    data = {}
    data['planners'] = [profile_planner(w,d) for w,d in [(256,4),(256,8),(512,8),(768,12)]]
    print('PLANNERS',rank,data['planners'],flush=True)
    name = 'de_dust2'
    row = next(r for r in rows.values() if r['map']==name and any(c[-1]==4800 for c in r['clips']))
    clip = next(c for c in row['clips'] if c[-1]==4800)
    item = read_clip(load_replay(row,0),clip)
    front = Frozen()
    with Renderer(TEAM_BUILD/'libeval.so',ASSET,name,NATIVE*5,backend='optix') as renderer:
        env = Online(SimpleNamespace(features=lambda rgb,cut:(None,None)),roads,renderer)
        env.switch(name)
        with torch.no_grad():
            (rgb,_,_,cut,idx,live,fresh),_,_,_ = env.human(item)
            data['render_ms'] = timing(lambda:env.human(item),1,3)['median']
            data['encoder_ms'] = timing(front.graph,1,20)['median']*((len(rgb)+RENDER-1)//RENDER)
            data['encode_flow_ms'] = timing(lambda:front.features(rgb,cut),1,3)['median']
            patches,flow = front.features(rgb,cut)
        net = Model('G').cuda()
        def step():
            net.zero_grad(set_to_none=True)
            out = visual(net,(rgb,patches,flow,cut,idx,live,fresh),tile=(128,256,384,512)[rank])
            out[0].mean().backward()
        data['tile'] = (128,256,384,512)[rank]
        data['learn_ms'] = timing(step,1,3)['median']
        data['peak_gb'] = torch.cuda.max_memory_allocated()/1e9
        env.close()
    print('PROFILE',rank,data,flush=True)
    (root/f'profile{rank}.json').write_text(json.dumps(data,indent=2))
