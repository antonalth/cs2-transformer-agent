"""Measure combat routing sensitivity independent of the planner and action features."""
from pathlib import Path
import torch

from . import pro_ppo as p
from .pro_sft import peak,path_for
from .pro_sft_fit import Combat
from .quick_team import flow


@torch.no_grad()
def main():
    torch.cuda.set_per_process_memory_fraction(.11)
    def read(path):
        return torch.load(path,weights_only=True,map_location='cpu',mmap=True)
    root=p.ROOT/'pro19'/p.ARM/'ppo_combat913'
    base=read(root/'step913.pt')
    newest=read(root/'latest.pt')
    net=p.build(p.ARM,newest['identity']['seed'])
    net.combat=Combat(net.body,True)
    net.cuda().eval()
    front=p.feed.Frozen(batch=32)
    name='visual_ffa01'
    data=read(Path('/cache')/name/'1.pt')
    cache=read(path_for(name,1,913))
    rows=[]
    for j in range(24):
        rgb=data['rgb'][:,j].contiguous().cuda()
        cut=data['reset'][:,j].bool().contiguous().cuda()
        patch,motion=front.features(rgb,cut)
        rows.append(tuple(t.cpu() for t in (rgb,patch,motion,flow(rgb,cut))))
    x=cache['features'][:,:len(rows)].transpose(0,1).flatten(0,1).cuda().float()
    def detect(tile):
        det=[]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            for row in rows:
                for args in zip(*(t.cuda().split(tile) for t in row)):
                    v=net.visual_map(*args)
                    det.append(peak(net,net.detect(v.flatten(1,2)).float()))
        return torch.cat(det)
    net.load_state_dict(base['net'])
    original=detect(128)
    current={k[4:]:v for k,v in newest['model'].items() if k.startswith('net.')}
    net.load_state_dict(current)
    latest=detect(128)
    live=detect(8)
    # Keep both the action input and the readout identical across comparisons.
    # Only the detector can cause a change in the mouse distribution here.
    neutral=net.body(x).view(-1,4,15)
    def action(d):
        y=net.combat.predict(x,d[:,:3])
        return net.combat.mix(neutral,y,d,d[:,3])[...,:2]
    def measure(label,a,b):
        change=(action(a)-action(b)).square().sum((1,2))/(2*p.TRAIN.sigma**2)
        toggled=(a[:,3]>0)!=(b[:,3]>0)
        shifted=(~toggled)&(a[:,3]>0)&((a[:,:2]-b[:,:2]).norm(dim=1)>8)
        print(label,len(a),'mean mouse KL',change.mean().item(),
              'flips',int(toggled.sum()),'jumps',int(shifted.sum()),
              'without switches',change.masked_fill(toggled|shifted,0.).mean().item())
    print('step',newest['step'],'peak GB',torch.cuda.max_memory_reserved()/1e9)
    measure('weight change',original,latest)
    measure('batch 8 vs 128',live,latest)


if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
