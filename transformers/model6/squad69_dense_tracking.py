"""Compare saved weights on the same recorded simulator frames, without GPU use."""
import argparse
import json
from pathlib import Path

import torch

from .squad69 import Model, LARGE
from .squad69_eval import turn_summary
from .squad69_planner_probe import load


@torch.no_grad()
def tracking(net, root):
    results = []
    for i in range(4):
        batch = load(root/f'dev_native_{i}.pt')
        for j in range(len(batch['source'])):
            d = {k:v[j:j+1] for k,v in batch.items() if k!='source'}
            d['patches'] = d['patches'].float()
            p,_,out = net(d)
            ticks = torch.arange(4)<d['ticks'][...,None]
            def mouse(x):
                return (x[...,:2]*ticks[...,None]).sum(-2)
            visible = d['labels'][...,2].gt(0).any(-1) & (d['ticks']>0)
            first = visible & ~visible.roll(1,2) & ~d['fresh']
            choice = p[...,0,2:8].unflatten(-1,(2,3)).argmax(-1)
            y = d['action'][...,0,2:4]
            valid = (y<3).all(-1) & (d['ticks']>0)
            results.append((mouse(d['action']),mouse(p),visible,first,out[...,0].amax(-1),
                            valid,(choice==y).all(-1)))
        print('native shard',i)
    target,pred,visible,first,score,valid,correct = map(torch.cat,zip(*results))
    found = score>0
    tp = int((found&visible).sum())
    return dict(n=int(valid.sum()),move=float(correct[valid].float().mean()),
                visible=int(visible.sum()),turn=turn_summary(target,pred,visible),
                first=turn_summary(target,pred,first),
                visible_error=float((target-pred).norm(dim=-1)[visible].mean()),
                precision=tp/int(found.sum()),recall=tp/int(visible.sum()))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints',type=Path)
    parser.add_argument('data',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    report = {}
    for tag in ('bc_latest','bc025'):
        state = load(args.checkpoints/(tag+'.pt'))
        assert state['arm']==LARGE
        with torch.device('meta'):
            net = Model(LARGE)
        net.load_state_dict((state['branch'] if tag=='bc_latest' else state)['net'],assign=True)
        print(tag,state['step'])
        row = dict(step=state['step'],**tracking(net.eval(),args.data))
        report[tag] = row
        print(row)
        args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
