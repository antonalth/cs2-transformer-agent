"""Compact relative tracks from measured empty-map runs. No frames or game geometry."""
import base64
import json

import numpy as np
import torch

from .single import SOURCE
from .slow_report import load


def report(root,args):
    folder = root/f'empty{args.until}'
    reference = load(SOURCE/'test_control.pt')
    truth = reference['human']
    n = len(truth)
    labels = dict(human='Demo',base='G200 start',G='G200 continued',A='A · one vector',
                  B='B · ordered',C='C · one + regions',D='D · ordered + regions',
                  B_static='B · no GRU',B_noprev='B · no prior action',B_one='B · one input',
                  A_sim='A · compact + sim',B_sim='B · compact + sim')
    packed,jammed = {},{}
    for name in labels:
        if name=='human':
            pose,keys = truth,reference['keys']
        else:
            if not (folder/f'{name}_3.pt').exists():
                continue
            parts = [load(folder/f'{name}_{i}.pt') for i in range(4)]
            pose = torch.cat((truth[:,:1],torch.cat([p['pose'] for p in parts])),1)
            keys = torch.cat([p['keys'] for p in parts])
        xy = pose[...,:2]
        travel = xy.diff(dim=1).norm(dim=-1).unflatten(1,(20,16)).sum(-1)
        drive = ((keys>0)&(keys<3)).any(-1).float().unflatten(1,(20,16)).mean(-1)
        stuck = (drive>=.75)&(travel<24)
        jammed[name] = stuck.sum(1)
        xy = ((xy[:,::4]-xy[:,:1])/4).round().int()
        delta = xy.diff(dim=1,prepend=xy[:,:1])
        if delta.abs().max()>127:
            raise ValueError(f'path discontinuity in {name}')
        yaw = (pose[:,::4,3:4]*256/360).round().int()%256
        samples = torch.cat((delta+128,yaw),-1).byte().flatten(1).numpy()
        flags = np.packbits(stuck.numpy(),axis=1,bitorder='little')
        raw = np.concatenate((samples,flags),1).tobytes()
        assert len(raw)==246*n
        packed[name] = dict(label=labels[name],data=base64.b64encode(raw).decode('ascii'))
    index = ((jammed['B']-jammed['B'].float().mean()).abs()+jammed['B_noprev']+
             jammed['human']).argmin().item()
    out = folder/'replay.json'
    out.write_text(json.dumps(dict(count=n,initial=index,rows=packed),separators=(',',':'))+chr(10))
    print(index+1,{k:int(v[index]) for k,v in jammed.items()},out.stat().st_size)
