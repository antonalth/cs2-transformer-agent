"""Cache causal G200 activations for CPU-only movement experiments."""
import argparse
from pathlib import Path

import torch

from .squad66 import STRIDE, Joint
from .squad69 import Model, LARGE
from .squad69_planner_probe import inputs, load


@torch.no_grad()
def extract(net, batch, cached=None):
    if cached is None:
        f = torch.stack([net.features(rgb, dino.float(), motion, fresh)[0]
                         for rgb, dino, motion, fresh in zip(
                             batch['rgb'], batch['patches'], batch['motion'], batch['fresh'])])
    else:
        assert batch['source'] == cached['source']
        f = cached['f']
    d = dict(f=f, **{k:batch[k] for k in ('pose','action','live','ticks','fresh','source')})
    raw, live, reset = inputs(d)
    team = net.planner(net.slow.embedding(raw), live, reset, True)
    saved = []
    hook = net.body.register_forward_pre_hook(lambda module, args: saved.append(args[0]))
    try:
        p, _, z = Joint.forward(net, f, d['live'], d['fresh'])
    finally:
        hook.remove()
    torch.testing.assert_close(net.project(team)[live], z[...,:128][live])
    # Check that later groups cannot affect the first plan.
    first = net.plan_group(raw[:,:,:1],live[:,:,:1],reset[:,:,:1],True)
    torch.testing.assert_close(first,z[:,:,:1],rtol=1e-4,atol=2e-5)
    assert f.size(2) == STRIDE*z.size(2)
    # Retain exactly what enters the action body and the pre-projection team output.
    return dict(team=team, z=z, visual=saved[0][...,:-64].clone(),
                cond=saved[0][...,-64:].clone(), logits=p[...,:8].clone(),
                **{k:v for k,v in d.items() if k!='f'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--cached-dev',type=Path)
    parser.add_argument('--branch',action='store_true')
    parser.add_argument('--train',action='store_true')
    args = parser.parse_args()
    state = load(args.checkpoint)
    step = state['step']
    assert state['arm']==LARGE
    with torch.device('meta'):
        net = Model(LARGE)
    net.load_state_dict((state['branch'] if args.branch else state)['net'],assign=True)
    net.eval()
    print('step',step,'cooldown branch',args.branch)
    if args.cached_dev:
        assert step==11729 and args.checkpoint.name=='bc025.pt' and not args.branch
    args.out.mkdir(exist_ok=True,parents=True)
    for split in (['dev','train'] if args.train else ['dev']):
        for i in range(4):
            name = args.out/f'{split}_{i}.pt'
            cached = None
            if split=='dev' and args.cached_dev:
                cached = load(args.cached_dev/f'bc025_{i}.pt')
            part = extract(net,load(args.data/f'{split}_human_{i}.pt'),cached)
            print(name,len(part['source']),int((part['ticks']>0).sum()))
            torch.save(dict(**part,step=step,branch=args.branch),name.with_suffix('.tmp'))
            name.with_suffix('.tmp').replace(name)


if __name__=='__main__':
    main()
