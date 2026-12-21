"""Matched post-PPO combat supervision. Training labels stay outside the live policy."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import torch

from . import pro_ppo as p
from .pro_duel_report import ROOT, OUT
from .rl_dm_local import returns

BASE = ROOT/'sft326'
SEED = 120326
SOURCES = [('visual_ffa01',i) for i in range(7)]+[('visual_ffa02',i) for i in range(4)]


def parent(step=326):
    if step in (730,913):
        path = ROOT/f'step{step}.pt'
        expected,tdm = {
            730: ('de6505802f7210144023520ba893afc9ccbc6d91b00f6337c9cddcb43a47aed4',2995200),
            913: ('7b8f984827ca150ac9f2c6707183a845b7f01ae353a857717b91411dfa8e07b0',10022400),
        }[step]
        with path.open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==expected
        state = torch.load(path,weights_only=True,map_location='cpu',mmap=True)
        ident = state['config']['identity']
        assert state['step']==step and state['config']['tag']==p.ARM
        assert ident['movement']['kind']=='sticky50'
        assert state['counts'][:2]==[dict(ffa=20029440),dict(tdm=tdm)]
        net = p.build(p.ARM,ident['seed'])
        net.load_state_dict(state['net'],strict=True)
        return net.eval().requires_grad_(False),dict(step=step,counts=state['counts'],sha256=expected)
    if step!=326:
        raise ValueError(step)
    meta = json.loads((OUT/'parent.json').read_text())
    path = OUT/'parent.pt'
    with path.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==meta['sha256']
    state = torch.load(path,weights_only=True,map_location='cpu',mmap=True)
    assert meta['step']==state['step']==326 and state['identity']['movement']['kind']=='sticky50'
    learner = p.Learner(p.build(p.ARM,state['identity']['seed']))
    learner.load_state_dict(state['model'],strict=True)
    return learner.net.eval().requires_grad_(False),meta


def peak(net,grid):
    score,index = grid[...,0].max(-1)
    values = grid[torch.arange(len(grid),device=grid.device),index]
    xy = net.image.centers[index]+net.image.stride*values[:,1:3]
    return torch.cat((xy,values[:,3:],score[:,None]),-1)


def path_for(name,i,step=326):
    return ROOT/f'sft{step}'/'features'/f'{name}-{i}.pt'


@torch.no_grad()
def cache(rank,smoke,step=326):
    net,meta = parent(step)
    net.cuda()
    front = p.feed.Frozen(batch=32)
    for name,i in SOURCES[rank::4]:
        path = path_for(name,i,step)
        path.parent.mkdir(exist_ok=True,parents=True)
        if path.is_file() and not smoke:
            continue
        start = time.monotonic()
        folder = Path('/cache')/name
        config = json.loads((folder/'index.json').read_text())
        assert config['ffa'] and config['pixels'] and config['perturb']==(name=='visual_ffa01')
        data = torch.load(folder/f'{i}.pt',map_location='cpu',weights_only=True,mmap=True)
        actions,records,labels = (data[k] for k in ('actions','records','labels'))
        assert actions.shape==(384,48,4,11)
        reward = returns(records,horizon=4)
        chosen = (labels*labels[...,3:]).sum(-2)
        assert (chosen[...,3]<=1).all()
        # One complete 24 s stream per POV. This cache predates stereo.
        # Extract the exact 512 values entering the final executor MLP.
        output = []
        for j in range(1 if smoke else 48):
            rgb = data['rgb'][:,j].contiguous().cuda()
            cut = data['reset'][:,j].bool().contiguous().cuda()
            assert cut[0]
            patch,motion = front.features(rgb,cut)
            live = torch.zeros(5,len(rgb),device='cuda',dtype=torch.bool)
            live[0] = True
            reset = ~live
            reset[0] = cut
            inputs = rgb,patch,motion,cut,None,torch.zeros(len(rgb),2,1500,device='cuda'),live,reset
            captured = []
            hook = net.body.register_forward_pre_hook(lambda module,x:captured.append(x[0]))
            try:
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    prediction,_,aux = p.sensory(net,inputs,tile=64)
                    features = torch.cat(captured)
                    if j==0:
                        assert features.shape==(384,512)
                        torch.testing.assert_close(net.body(features).float().view(-1,4,15),prediction[0],
                                                   atol=.06,rtol=.02)
            finally:
                hook.remove()
            output.append((features.cpu(),peak(net,aux).cpu()))
        feats,det = (torch.stack(x,1) for x in zip(*output,strict=True))
        assert torch.isfinite(feats).all() and torch.isfinite(det).all()
        if not smoke:
            bank = dict(parent=meta['sha256'],source=name,shard=i,features=feats,detector=det,
                        target=chosen,actions=actions.clone(),reward=reward,ticks=records[...,5].clone())
            p.store(path,bank)
        print(json.dumps(dict(event='features',source=name,shard=i,shape=list(feats.shape),
            positives=int(chosen[...,3].sum()),seconds=round(time.monotonic()-start,2),
            peak_gb=torch.cuda.max_memory_reserved()/1e9)),flush=True)
        if smoke:
            return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task',choices=('cache','train','eval','vision'))
    parser.add_argument('rank',type=int,choices=range(4))
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--name',default='paired')
    parser.add_argument('--step',type=int,choices=(326,730,913),default=326)
    args = parser.parse_args()
    if not args.name.isidentifier() or os.getenv('M7_SOUND')!='balanced' or os.getenv('M7_HRTF')!='steam':
        parser.error('expected a simple run name and production audio settings')
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(.105 if args.step in (730,913) else .18,0)
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.task=='cache':
            cache(args.rank,args.smoke,args.step)
        elif args.step in (730,913):
            root = ROOT/f'sft{args.step}'/args.name
            if args.task=='train':
                from .pro_sft_fit import train
                train(root,'C',args.smoke,parent_step=args.step,phases=1)
            elif args.task=='eval' and args.step==730:
                from .pro_sft_pair import evaluate
                evaluate(args,root)
            else:
                parser.error('expected cache or train, or eval for step 730')
        else:
            from .pro_sft_fit import run
            run(args,BASE/args.name)


if __name__=='__main__':
    main()
