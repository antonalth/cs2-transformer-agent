"""Score the actual G200 executor, plus an offline comparison with perfect plans."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .executor import relative
from .squad69_human_keys import compare, crossfit, metrics
from .squad69_planner_probe import load, positions


def clips(root, split='dev'):
    parts = [load(root / f'{split}_{i}.pt') for i in range(4)]
    assert len({(p['step'],p['branch']) for p in parts}) == 1
    sources = [x for part in parts for x in part['source']]
    series = np.unique([x[0] for x in sources],return_inverse=True)[1]
    return dict(source=sources,series=torch.from_numpy(series),step=parts[0]['step'],
                **{k:torch.cat([p[k] for p in parts]) for k in parts[0]
                   if isinstance(parts[0][k],torch.Tensor)})


def actual(d):
    p = d['logits']
    first = d['action'][...,0,2:4].long()
    mask = (d['ticks']>0) & (first<3).all(-1)
    mask[:,:,0] = False
    dif = (p[...,:2]-d['action'][...,:2]).sum(-2)
    keys = metrics(p[...,0,2:8].unflatten(-1,(2,3))[mask],first[mask])
    keys['mouse_net_error_deg'] = dif[mask].norm(dim=-1)
    xy,_ = positions(d['z'])
    pose = d['pose']
    t = torch.arange(0,p.size(2),8)
    pos = pose[:,:,t]
    result = {}
    for i,dt in enumerate((8,16,24,32,80,160,240)):
        future = pose[:,:,t+dt]
        valid = (pos[...,7]>0) & (future[...,7]>0)
        target = relative(pos,future)[...,:2][valid]
        pred = xy[...,i,:][valid]
        err = (pred-target).norm(dim=-1)
        result[str(dt/16)] = dict(n=len(err),error=float(err.mean()),
                                  predicted=float(pred.norm(dim=-1).mean()),
                                  actual=float(target.norm(dim=-1).mean()))
    return keys, d['series'][:,None,None].expand_as(mask)[mask], result


def oracle(d):
    """Interpolate sparse samples or use dense ones, in identical coordinate frames.

    All path variants below leak the future on purpose. The scoring model gets
    only the 250 ms segment starting now. These are information diagnostics.
    """
    t = torch.arange(32)
    begin = ((t-1)//8).clamp_min(0)*8
    label = d['action'][...,0,2:4].long()
    ok = (t>0) & (d['ticks']>0) & (label<3).all(-1) & (d['pose'][:,:,begin+16,7]>0)
    y = label[ok]
    series = d['series'][:,None,None].expand_as(ok)[ok]
    pose = d['pose']
    anchor = pose[:,:,begin][ok]
    cur = pose[:,:,t][ok]
    def local(index):
        return relative(anchor,pose[:,:,index][ok])[:,:2]
    def segment(stride):
        def lerp(index):
            left = (index//stride)*stride
            u = ((index-left)/stride).expand_as(ok)[ok][:,None]
            return (1-u)*local(left)+u*local(left+stride)
        return lerp(t+4)-lerp(t)
    base = torch.cat((d['logits'][...,0,2:8][ok],((t-begin)/8).expand_as(ok)[ok][:,None]),1)
    rows = {}
    for name,x in [('calibrated',None),('step_500ms',segment(8)),('step_250ms',segment(4)),
                   ('step_125ms',segment(2)),('step_62ms',segment(1)),
                   ('step_62ms_current_view',relative(cur,pose[:,:,t+4][ok])[:,:2])]:
        h = base if x is None else torch.cat((base,x,x.abs()),1)
        rows[name] = metrics(crossfit(h,y,series),y)
    return dict(vs_base=compare('calibrated',rows,series),
                vs_500ms=compare('step_500ms',rows,series))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('folders',type=Path,nargs='+')
    args = parser.parse_args()
    base = clips(args.folders[0])
    ckpts, score = {}, {}
    for path in args.folders:
        d = clips(path)
        assert base['source']==d['source']
        for key in ('pose','ticks','action'):
            torch.testing.assert_close(base[key],d[key])
        keys,group,xy = actual(d)
        ckpts[path.name] = dict(step=d['step'],position=xy)
        score[path.name] = keys
        print(path.name,d['step'],{k:float(v.mean()) for k,v in keys.items()},xy)
    report = dict(ckpts=ckpts,keys=compare(args.folders[0].name,score,group),oracle=oracle(base))
    for k,m in report['oracle']['vs_500ms']['scores'].items():
        print(k,m)
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
