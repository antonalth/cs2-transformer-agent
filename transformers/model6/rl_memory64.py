"""Does 6.4 need a long history? Keep the current image and earlier half-second fixed."""
import argparse
import json
from pathlib import Path

import torch

from .executor_report import bootstrap
from .executor import relative
from .rl_single import restore
from .single import SOURCE, CHANNELS, demo_input
from .executor_data import read
from .slow import tokens


@torch.no_grad()
def probe(net,data):
    # Compare identical decisions on the last 20 s of each demo, not short cold starts.
    start = 44*16
    h = data['h']
    x = tokens(h)
    true = data['action'][:,start:,...,2:4].long()
    views = h[:,start:]
    local = demo_input(views)
    # Exact truncation for all 40 refreshes. Earlier state never enters the
    # final token, even in the summary of the previous eight observations.
    full = net.slow(x)[0][:,start//8:]
    messages = {'full':full,'zero':torch.zeros_like(full),'shuffle':full.roll(1,0)}
    for seconds in (0,1,2,4,8,16,32):
        length = 2*seconds+1
        windows = x[:,start//8-length+1:].unfold(1,length,1).transpose(-1,-2)
        flat = windows.flatten(0,1)
        def last(seq):
            seq = seq.clone()
            seq[:,0,512:] = 0
            return net.slow(seq)[0][:,-1]
        z = torch.cat([last(part) for part in flat.split(256)])
        messages[str(seconds)] = z.view_as(full)
    messages['half'] = net.slow(x[:,start//8:].reshape(-1,1,1536))[0].view_as(full)
    ci = bootstrap([v[0] for v in data['names']])
    pose = data['pose']
    target = relative(pose[:,start:start+1],pose[:,[start+16*s for s in (5,10,20)]])[...,:2]
    out = dict(stationary_error=target.norm(dim=-1).mean(0).tolist(),
               trainable=sum(p.numel() for p in net.parameters()),
               planner=sum(p.numel() for p in net.slow.parameters()))
    for key,z in messages.items():
        p,_ = net.execute(views,local,z.repeat_interleave(8,1))
        xy,a,b,flags = p.split(CHANNELS,-1)
        pred = torch.stack((a.argmax(-1),b.argmax(-1)),-1)
        if key=='full':
            reference = pred
        valid = (true<3).all(-1)
        denom = valid.sum((1,2)).clamp_min(1)
        acc = (((pred==true).all(-1)&valid).sum((1,2))/denom).cpu()
        if key=='full':
            correct = acc
        xy = net.forecast(z[:,0])[:,14:].view(-1,3,2)*target.new_tensor([450.,700.,1050.])[:,None]
        errors = (xy-target).norm(dim=-1)
        if key=='full':
            whole = errors
        out[key] = dict(error=errors.mean(0).tolist(),
                        forecast_delta=[ci(u,v) for u,v in zip(errors.T,whole.T)],
                        accuracy=float(acc.mean()),delta=ci(acc,correct),
                        changed=float((pred!=reference).any(-1).float().mean()))
    return out


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('model')
    args = p.parse_args()
    if not args.name.isidentifier() or not (args.model.isidentifier() or args.model.isdecimal()):
        p.error('invalid checkpoint')
    root = Path('/out')/args.name
    torch.set_num_threads(8)
    path = root/f'{args.model}.pt'
    result = probe(restore(path,device='cpu'),read(SOURCE,'test',device='cpu'))
    print(json.dumps(result,indent=2))
    (root/f'{args.model}_memory.json').write_text(json.dumps(result,indent=2,allow_nan=False))
