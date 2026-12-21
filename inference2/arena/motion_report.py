"""Audit live movement without treating an input command as an observed view angle."""
import json
from pathlib import Path
import re
import sys
import numpy as np


def audit(root):
    policy = (root/'policy.log').read_text()
    threshold = float(re.search(r'threshold ([.0-9]+)',policy)[1])
    with np.load(root/'trace.npz',allow_pickle=False) as t:
        frames, events = t['frame_ns'], t['events']
        conf = t['confidence']
        plan = t['plans']
    # Flag visual branch changes. Adjacent active frames may still track different
    # players. They are not labeled with a target identity by the policy.
    gate = conf>threshold
    valid = np.diff(frames)<100_000_000
    change = np.diff(gate) & valid
    turn = plan[:,:,:2].sum(1)
    jump = np.linalg.norm(np.diff(turn,axis=0),axis=-1)
    high = jump>=np.percentile(jump[valid],95)
    short = change[1:] & change[:-1]
    # Only use complete consecutive 8-decision windows, with all four native
    # ticks dispatched. The game applies additional scaling while scoped.
    counts = np.bincount(np.searchsorted(frames,events['frame']),minlength=len(frames))
    dst = np.zeros((len(frames),4,2))
    dst[np.searchsorted(frames,events['frame']), events['tick']] = np.stack(
        [events['dx'], -events['dy']],axis=-1)*.044
    idx = np.arange(len(frames)//8*8).reshape(-1,8)
    idx = idx[(counts[idx]==4).all(1)&(np.diff(frames[idx],axis=1)<100_000_000).all(1)]
    delta = dst[idx].reshape(-1,32,2)
    net = np.linalg.norm(delta.sum(1),axis=1)
    length = np.linalg.norm(delta,axis=2).sum(1)
    small = (net>1)&(net<=4)
    turns = np.diff(np.r_[False,gate,False].astype(int))
    segments = np.where(turns<0)[0]-np.where(turns>0)[0]
    return dict(decisions=len(frames), visual_gate_switches=int(change.sum()),
                switch_fraction=round(change.sum()/valid.sum(),4), one_frame_flips=int(short.sum()),
                one_frame_active=int((segments==1).sum()), active_runs=len(segments),
                abrupt_p95_deg=round(float(np.percentile(jump[valid],95)),2),
                switch_fraction_in_largest_changes=round(change[high].sum()/(high&valid).sum(),4),
                half_seconds=len(idx), small=len(net[small]),
                direct_small=int((net[small]>.9*length[small]).sum()),
                direct_fraction=round((net[small]>.9*length[small]).mean(),4),
                command_deg_s=round(2*length.mean(),2),
                over_35=round((net>35).mean(),4))


if __name__=='__main__':
    print(json.dumps({Path(r).name:audit(Path(r)) for r in sys.argv[1:]},indent=2))
