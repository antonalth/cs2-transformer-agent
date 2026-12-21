"""Run matched 24-player FFA. The observer only records outcomes."""
import gc
import json
import time

import numpy as np
import torch

from . import pro_combat as pc
from .pro_sft import p,parent,peak
from .pro_sft_fit import install

BATCH = 16
SEEDS = (43600170,43600270,43600370,43600470)
GROUPS = (tuple('ABCD'),('parent','old','C_mouse','D_mouse'),('C_keys','D_keys','C_trigger','D_trigger'))
EXTRAS = ('C_pool','C_rgb','C_filter','C_first')


class Smooth(torch.nn.Module):
    """Test a causal, one-tick mean delay, including the seam between chunks."""
    def __init__(self,head,reset):
        super().__init__()
        self.head,self.reset = head,reset
        self.previous = torch.zeros(len(reset),2,device=reset.device)

    def forward(self,*args):
        controls = self.head(*args)
        last = self.previous.masked_fill(self.reset[:,None],0.)
        steps = []
        for delta in controls[...,:2].clamp(-30.,30.).unbind(1):
            last = (last+delta)*.5
            steps.append(last)
        self.previous = last
        return torch.cat((torch.stack(steps,1),controls[...,2:]),-1)


class SwapDetector(torch.nn.Module):
    """Keep the M7 trunk, queries, executor and navigation. Only vary the three coordinates and gate."""
    def __init__(self,head,name,rgb):
        super().__init__()
        self.head,self.rgb = head,rgb
        self.reference = None
        if name=='C_rgb':
            options = torch.load(pc.dm.checkpoint_path(pc.OLD),weights_only=True,map_location='cpu',mmap=True)['dm']
            assert options['threshold']==0 and not options['focus'] and options['gate'][1]==2.
            self.reference = pc.dm.Local(pixels=True)
            self.reference.load_state_dict(options['local']['head'],strict=True)
            self.reference = self.reference.eval().requires_grad_(False).to(rgb.device)
        else:
            assert name=='C_pool'

    def forward(self,x,aux,image,base):
        if self.reference is not None:
            score,point = self.reference.read(self.reference(self.rgb))
            score = score.masked_fill(point[:,2]>2.,0.)
        else:
            score,index = aux[...,0].max(-1)
            centers = image.centers
            near = (centers-centers[index,None]).abs().amax(-1)<=image.stride
            weights = (2*aux[...,0]).masked_fill(~near,-1e4).softmax(-1)
            xy = centers+image.stride*aux[...,1:3]
            point = (torch.cat((xy,aux[...,3:]),-1)*weights[...,None]).sum(1)
        self.last = torch.cat((point[:,:2],score[:,None]),-1)
        return self.head.mix(base,self.head.predict(x,point),point,score)


def play(env,eye,net,seed,smoke,old):
    if old:
        options = torch.load(pc.dm.checkpoint_path(pc.OLD),weights_only=True,map_location='cpu',mmap=True)['dm']
        oldnet = pc.dm.Network(pc.OLD).requires_grad_(False)
        data = pc.pair(env,eye,net,oldnet,options,seed,'old',64 if smoke else 960,scoreboard=True)
        data['det'] = data.pop('targets')[...,3:]
        data['actions'] = data['actions'][:,:,1]
        del data['after']
        return data
    read = pc.observer(env)
    rows = []
    def record(u,aux):
        world = read(env.ids().int().contiguous())
        world[:,1:1+env.participants,7] = env.match_totals[...,1]
        inject = getattr(net,'combat',None)
        det = inject.last if isinstance(inject,SwapDetector) else peak(net,aux)[:,[0,1,3]]
        rows.append((world,u.clone(),det))
    trace,initial,_ = p.collect(env,eye,net,None,None,'ffa',seed,smoke,
                                evaluate=True,sticky50=True,observer=record)
    truth,actions,det = (torch.stack(v,1).cpu().numpy() for v in zip(*rows,strict=True))
    return dict(initial=initial.cpu().numpy(),trace=trace[:,0].cpu().numpy(),truth=truth,
                actions=actions,det=det,match_scores=env.match_totals[...,0].cpu().numpy(),
                ids=env.ids().cpu().numpy())


@torch.no_grad()
def evaluate(args,root):
    models = [group[args.rank] for group in GROUPS]
    if args.task=='vision':
        models = EXTRAS
    elif args.smoke:
        models = ['old','D']
    folder = root/'matches'
    folder.mkdir(exist_ok=True,parents=True)
    net,meta = parent()
    vision = p.feed.encoder(p.feed.VISION)
    bank = p.feed.load_scenes()
    with p.feed.Renderer(p.feed.TEAM_BUILD/'libeval.so',p.feed.ASSET,'de_dust2',30,backend='optix') as r:
        for name in models:
            arm,_,mode = name.partition('_')
            if hasattr(net,'combat'):
                del net.combat
            signature = meta['sha256']
            if arm not in ('old','parent'):
                phase = 1 if name=='C_first' else 2
                install(net,root/f'{arm}-{phase}.pt',meta,'both' if name in EXTRAS else mode or 'both')
                signature = json.loads((root/f'{arm}.json').read_text())['metrics'][phase-1]['digest']
            elif arm=='old':
                signature = pc.OLD
            net.cuda().eval()
            for i,seed in enumerate(SEEDS[:1] if args.smoke else SEEDS):
                if name in EXTRAS and i!=args.rank and not args.smoke:
                    continue
                path = folder/f'{name}-{i}.npz'
                if path.exists() and not args.smoke:
                    with np.load(path) as a:
                        assert a['seed']==seed and a['signature']==signature and a['controller']==name
                    continue
                start = time.monotonic()
                print('starting',name,seed,flush=True)
                env = p.worlds(r,bank,'ffa',BATCH)
                if name in ('C_rgb','C_pool'):
                    net.combat = SwapDetector(net.combat,name,env.rgb)
                eye = p.SharedCamera(env,net,vision)
                if name=='C_filter':
                    net.combat = Smooth(net.combat,eye.reset)
                try:
                    data = play(env,eye,net,seed,args.smoke,arm=='old')
                finally:
                    eye.close()
                    if hasattr(net,'current'):
                        del net.current
                t = data['trace']
                assert all(np.isfinite(v).all() for v in data.values())
                np.testing.assert_array_equal((data['truth'][:,:,1:,2]>0).any(-1),t[...,7]>0)
                np.testing.assert_array_equal(data['actions'][...,9].max(-1)>0,t[...,18]>0)
                np.testing.assert_array_equal(np.take_along_axis(data['match_scores'],data['ids'],1)[:,0],
                                              t[...,10].sum(1))
                if not args.smoke:
                    with path.with_suffix('.tmp').open('wb') as f:
                        np.savez_compressed(f,seed=seed,controller=name,signature=signature,**data)
                    path.with_suffix('.tmp').replace(path)
                print(name,seed,'kills/deaths',t[...,10:12].sum((0,1)),'GB',
                      round(torch.cuda.max_memory_reserved()/1e9,2),'seconds',
                      round(time.monotonic()-start,1),flush=True)
                del eye,env,data
                gc.collect()
                torch.cuda.empty_cache()
