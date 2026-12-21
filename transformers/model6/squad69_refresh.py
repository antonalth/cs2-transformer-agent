"""Check replan boundaries on saved G200 matches and held-out human clips."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .squad69_dense_eval import clips
from .squad69_human_keys import compare, metrics
from .squad69_planner_probe import model, positions


def match_phases(root, tag):
    """Compare the first and other decisions of each block in the same life.

    At 16 Hz the plan computed at frame 8j first acts at 8j+1. The movement
    labels are stored at the current decision. A camera change is observed
    between current and next poses. Use complete blocks, with a previous plan
    available and no spawn between the previous issue and the last outcome.
    """
    chunks = []
    for i in range(4):
        with np.load(root/f'{tag}_dm_{i}.npz') as raw:
            np.testing.assert_array_equal(raw['start'],np.load(root/f'start_dm_{i}.npy'))
            chunks.append(raw['trace'])
    x = torch.from_numpy(np.concatenate(chunks))
    start = torch.arange(8,x.size(2)-9,8)
    window = x[:,:,start[:,None]+torch.arange(-8,10)]
    ok = (window[...,12]>0).all(-1) & (window[...,1:,17]==0).all(-1)
    group = torch.arange(len(x))[:,None,None].expand_as(ok)[ok]
    b = window[ok][:,8:]
    angles = (b[...,3:5].diff(dim=1)+180)%360-180
    change = angles.diff(dim=1).norm(dim=-1)
    speed = angles[:,1:].norm(dim=-1)
    switch = (b[:,1:9,5:7]!=b[:,:8,5:7]).any(-1).float()
    vals = dict(key_change_pct=switch*100,turn=speed,turn_change=change,
                snap_pct=(speed>20).float()*100)
    records = {name:{k:fn(v) for k,v in vals.items()} for name,fn in (
        ('other',lambda v:v[:,1:].mean(1)), ('first',lambda v:v[:,0]))}
    out = compare('other',records,group)
    out['by_step'] = {k:v.mean(0).tolist() for k,v in vals.items()}
    return out


def world_xy(pose,xy):
    yaw = pose[...,3].deg2rad()
    f,r = xy.unbind(-1)
    return pose[...,:2]+torch.stack((f*yaw.cos()+r*yaw.sin(),f*yaw.sin()-r*yaw.cos()),-1)


@torch.no_grad()
def replay(net,d):
    t = torch.arange(8,32,8)
    pose = d['pose']
    xy,_ = positions(d['z'])
    output = {}
    for i in range(3):
        # Compare predictions for identical absolute instants in a common frame.
        old = world_xy(pose[:,:,t-8],xy[:,:,:-1,i+1])
        new = world_xy(pose[:,:,t],xy[:,:,1:,i])
        # Give the previous prediction the benefit of perfect progress since
        # issue, retaining its predicted world-space displacement for the rest.
        old_now = world_xy(pose[:,:,t-8],xy[:,:,:-1,0])
        anchored = pose[:,:,t,:2]+(old-old_now)
        actual = pose[:,:,t+8*(i+1)]
        ok = (actual[...,7]>0) & (pose[:,:,t-8,7]>0) & (pose[:,:,t,7]>0)
        err = lambda p:(p[ok]-actual[...,:2][ok]).norm(dim=-1)
        groups = d['series'][:,None,None].expand_as(ok)[ok]
        rows = {k:dict(error=err(p)) for k,p in
                [('new',new),('old',old),('mean',(old+new)/2),
                 ('anchored',anchored),('anchored_mean',(anchored+new)/2)]}
        row = compare('old',rows,groups)
        row['revision'] = float((old-new)[ok].norm(dim=-1).mean())
        output[f'next_{(i+1)/2}s'] = row

    # Keep visual observations fixed. Test a new, old or halfway blended
    # 64-D conditioning on the first action of each refreshed plan.
    t = t+1
    keys = d['action'][:,:,t,0,2:4].long()
    valid = (keys<3).all(-1) & (d['ticks'][:,:,t]>0) & d['live'][:,:,t-9]
    groups = d['series'][:,None,None].expand_as(valid)[valid]
    visual = d['visual'][:,:,t][valid]
    old,new = [d['cond'][:,:,idx][valid] for idx in (t-1,t)]
    mouse = d['action'][:,:,t,:,:2][valid].sum(1)
    prev = d['logits'][:,:,t-1,:,:2][valid].sum(1)
    rows = {}
    for name,c in [('new',new),('mean',(old+new)/2),('old',old)]:
        p = net.action(net.body(torch.cat((visual,c),1))).unflatten(-1,(4,15))
        if name=='new':
            torch.testing.assert_close(p[...,:8],d['logits'][:,:,t][valid],atol=2e-5,rtol=1e-4)
        m = p[...,:2].sum(1)
        rows[name] = dict(**metrics(p[:,0,2:8].unflatten(-1,(2,3)),keys[valid]),
                          mouse_error=(m-mouse).norm(dim=-1),mouse_change=(m-prev).norm(dim=-1))
    output['first_action'] = compare('new',rows,groups)
    # Remove the contribution of the far head to conditioning only, leaving
    # all other learned features and the timing exactly as they were.
    frames = torch.arange(1,d['ticks'].size(2))
    y = d['action'][:,:,frames,0,2:4].long()
    ok = (y<3).all(-1) & (d['ticks'][:,:,frames]>0)
    future = d['z'][:,:,(frames-1)//8,152:][ok]
    c = d['cond'][:,:,frames][ok]
    fast = d['visual'][:,:,frames][ok]
    changes = {}
    for arm,cond in [('normal',c),('no_far',c-future@net.guide.weight[:,-6:].T),
                     ('no_plan',torch.zeros_like(c))]:
        p = net.action(net.body(torch.cat((fast,cond),1))).unflatten(-1,(4,15))
        if arm=='normal':
            torch.testing.assert_close(p[...,:8],d['logits'][:,:,frames][ok],atol=2e-5,rtol=1e-4)
        m = p[...,:2].sum(1)
        mouse = d['action'][:,:,frames,:,:2][ok].sum(1)
        changes[arm] = dict(**metrics(p[:,0,2:8].unflatten(-1,(2,3)),y[ok]),
                            mouse_error=(m-mouse).norm(dim=-1))
    output['plan_use'] = compare('normal',changes,d['series'][:,None,None].expand_as(ok)[ok])
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('cache',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    report = {}
    for tag in ('bc025','bc050'):
        net,step = model(args.root/f'{tag}.pt')
        data = clips(args.cache/tag)
        assert step==data['step']
        row = dict(step=step,human=replay(net,data))
        for suffix in ('','_no_plan'):
            row['tdm'+suffix] = match_phases(args.root/'matches',tag+suffix)
        report[tag] = row
        print(tag,step,'complete TDM blocks',row['tdm']['n'])
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
