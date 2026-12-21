"""Small causal movement heads on frozen G200 features, trained on human demos only.

At frame t the slow head predicts a sequence in parallel. At t+1,...,t+8
the fast head starts with the aligned token, then corrects it using vision.
Only the separate loss function and diagnostics can access future labels.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from .executor import relative
from .squad66 import STRIDE
from .squad69_dense_eval import clips
from .squad69_human_keys import compare, metrics

WIDTH = 64
STEPS = 80


def examples(d):
    """Group decisions by plan issue time. Drop the padded final action and all deaths."""
    count = d['live'].size(2)
    start = torch.arange(0,count,STRIDE)
    alive = d['live'][:,:,start]
    assert not (d['live'][:,:,1:] & ~d['live'][:,:,:-1]).any()
    assert not (d['fresh'][:,:,1:] & d['live'][:,:,1:]).any()
    t = start[:,None]+torch.arange(1,STRIDE+1)
    def fast(name):
        return d[name][:,:,t.clamp_max(count-1)][alive]
    keys = fast('action')[...,0,2:4].long()
    mask = (t<count).expand(*alive.shape,STRIDE)[alive]
    mask &= (fast('ticks')>0) & (keys<3).all(-1) & fast('live')
    assert int(mask.sum())==int(((d['ticks'][:,:,1:]>0)&
                                (d['action'][:,:,1:,0,2:4]<3).all(-1)).sum())

    # Position and heading relative to issue. Local movement uses the heading
    # at each future token. This is a label, never an input to the fast model.
    tau = torch.arange(1,STEPS+1)
    now = d['pose'][:,:,start][alive]
    path = d['pose'][:,:,start[:,None]+tau][alive]
    later = d['pose'][:,:,start[:,None]+tau+4][alive]
    ok = path[...,7]>0
    motion_ok = ok & (later[...,7]>0)
    delta = relative(now[:,None],path)
    angle = delta[...,3:4].deg2rad()
    local = relative(path,later)[...,:2]
    scale = (tau*14.).clamp_max(450.)
    target = torch.cat((delta[...,:2]/scale[:,None], angle.sin(),angle.cos(),
                        local/50.),-1)
    weight = torch.cat([ok[...,None].expand(-1,-1,4),
                        motion_ok[...,None].expand(-1,-1,2)],-1)
    return dict(plan=d['z'][alive][:,:128], team=d['team'][alive], visual=fast('visual'),
                original=fast('logits')[...,0,2:8].unflatten(-1,(2,3)),
                keys=keys,mask=mask,target=target,weight=weight,
                series=d['series'][:,None,None].expand_as(alive)[alive])


@dataclass(frozen=True)
class Config:
    horizon: int = 32
    static: bool = False
    recurrent: bool = False
    auxiliary: bool = True
    attention: bool = False
    blind: bool = False
    team: bool = False
    sparse: bool = False


class Dense(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.c = c
        self.base = nn.Linear(1024 if c.team else 128,2*WIDTH)
        self.frame = nn.Linear(288,WIDTH)
        self.clock = nn.Parameter(torch.randn(STEPS,WIDTH)*.15)
        self.age = nn.Parameter(torch.randn(STRIDE,WIDTH)*.1)
        self.token = nn.Linear(WIDTH,WIDTH)
        self.forecast = nn.Linear(WIDTH,6)
        self.correct = nn.GRUCell(WIDTH,WIDTH)
        self.output = nn.Linear(WIDTH,6)
        if c.attention:
            self.query = nn.Linear(WIDTH,WIDTH)
            self.context = nn.Linear(WIDTH,WIDTH)

    def forward(self,slow,visual,intervention='normal'):
        # All proposed tokens depend on the SAME observed prefix.
        center,scale = self.base(slow).chunk(2,-1)
        time = self.clock[:self.c.horizon]
        tokens = self.token(F.silu(center[:,None]+(1+scale[:,None])*time)).tanh()
        forecast = self.forecast(tokens)
        v = self.frame(visual)+self.age
        if intervention=='swap':
            tokens = tokens.roll(len(tokens)//2,0)
        if intervention in ('swap_tail','swap_after_2s'):
            k = STRIDE if intervention=='swap_tail' else 32
            tokens = torch.cat((tokens[:,:k],tokens[:,k:].roll(len(tokens)//2,0)),1)
        if intervention=='pool_tail':
            tail = tokens[:,STRIDE:]
            tokens = torch.cat((tokens[:,:STRIDE],tail.mean(1,keepdim=True).expand_as(tail)),1)
        if intervention=='reverse':
            tokens = torch.cat((tokens[:,:STRIDE].flip(1),tokens[:,STRIDE:]),1)
        if self.c.blind:
            proposal = torch.zeros_like(v)
        elif self.c.static:
            proposal = tokens[:,:1].expand_as(v)
        else:
            proposal = tokens[:,:STRIDE]
        if self.c.attention:
            weights = (self.query(v)@tokens.transpose(1,2)/WIDTH**.5).softmax(-1)
            proposal = proposal + self.context(weights@tokens)
        if self.c.recurrent:
            # Carry the correction forward within each block. The change in the
            # planned state moves the prior at the next step. Reset on refresh.
            residual = 0.
            out = []
            for frame,prior in zip(v.unbind(1),proposal.unbind(1)):
                h = self.correct(frame,prior+residual)
                out.append(h)
                residual = h-prior
            updated = torch.stack(out,1)
        else:
            updated = self.correct(v.flatten(0,1),proposal.flatten(0,1)).view_as(v)
        return self.output(updated).unflatten(-1,(2,3)),forecast


def loss(net,batch,residual=False):
    logits,pred = net(batch['team' if net.c.team else 'plan'],batch['visual'])
    if residual:
        logits = logits + batch['original']
    use = batch['mask']
    bc = F.cross_entropy(logits[use].flatten(0,1),batch['keys'][use].flatten())*2
    if not net.c.auxiliary:
        return bc
    n = net.c.horizon
    delta = F.smooth_l1_loss(pred,batch['target'][:,:n],reduction='none',beta=.25)
    valid = batch['weight'][:,:n]
    if net.c.sparse:
        delta,valid = delta[:,STRIDE-1::STRIDE],valid[:,STRIDE-1::STRIDE]
    return bc + .75*(delta*valid).sum()/valid.sum().clamp_min(1)


def fit(c,train,seed,epochs,residual=False):
    torch.manual_seed(seed)
    net = Dense(c)
    if residual:
        nn.init.zeros_(net.output.weight)
        nn.init.zeros_(net.output.bias)
    opt = torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.03)
    rng = torch.Generator().manual_seed(seed+500)
    for epoch in range(epochs):
        opt.param_groups[0]['lr'] = .004*(1-.85*epoch/epochs)
        for idx in torch.randperm(len(train['plan']),generator=rng).split(256):
            batch = {k:train[k][idx] for k in ('team' if c.team else 'plan','visual','keys',
                                               'mask','target','weight','original')}
            opt.zero_grad(set_to_none=True)
            error = loss(net,batch,residual)
            error.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
    return net.eval()


@torch.no_grad()
def evaluate(net,dev,residual=False):
    c = net.c
    slow = dev['team' if c.team else 'plan']
    use = dev['mask']
    def forward(mode):
        return net(slow,dev['visual'],mode)
    logits,pred = forward('normal')
    def score(p):
        if residual:
            p = p+dev['original']
        return metrics(p[use],dev['keys'][use])
    rows = dict(normal=score(logits))
    modes = [] if c.blind else ['swap','reverse']
    if c.attention:
        modes.extend(['swap_tail','pool_tail'])
        if c.horizon>32:
            modes.append('swap_after_2s')
    for mode in modes:
        alt = forward(mode)[0]
        rows[mode] = score(alt)
    # Perturb every later observation. No early decision or plan may change.
    v = dev['visual'].clone()
    v[:,4:] = v[:,4:].roll(1,0)
    check,forecast = net(slow,v)
    torch.testing.assert_close(check[:,:4],logits[:,:4])
    torch.testing.assert_close(forecast,pred)
    err = {}
    if c.auxiliary:
        for n in (1,4,8,16,32,80):
            if n>pred.size(1):
                break
            valid = dev['weight'][:,n-1]
            diff = pred[:,n-1]-dev['target'][:,n-1]
            err[n] = dict(xy=float(diff[valid[:,0],:2].norm(dim=-1).mean()*min(14*n,450)),
                          local=float(diff[valid[:,4],4:].norm(dim=-1).mean()*50),
                          local_zero=float(dev['target'][valid[:,4],n-1,4:].norm(dim=-1).mean()*50))
    return rows,err


ARMS = {
    'vision':Config(blind=True,auxiliary=False),
    'vision_memory':Config(blind=True,auxiliary=False,recurrent=True),
    'held':Config(static=True,auxiliary=False),
    'indexed':Config(auxiliary=False),
    'held_aux':Config(static=True),
    'dense8':Config(horizon=8),
    'dense32':Config(),
    'dense80':Config(horizon=80),
    'read32':Config(attention=True),
    'read80':Config(horizon=80,attention=True),
    'held_memory':Config(static=True,recurrent=True),
    'held_memory_noaux':Config(static=True,recurrent=True,auxiliary=False),
    'indexed_memory':Config(recurrent=True,auxiliary=False),
    'sparse_memory':Config(recurrent=True,sparse=True),
    'dense_memory':Config(recurrent=True),
    'read_memory':Config(recurrent=True,attention=True),
    'read80_memory':Config(horizon=80,recurrent=True,attention=True),
    'wide_memory':Config(recurrent=True,attention=True,team=True),
}


def average(items):
    return {k:torch.stack([item[k] for item in items]).mean(0) for k in items[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--seeds',type=int,default=3)
    parser.add_argument('--epochs',type=int,default=8)
    parser.add_argument('--residual',action='store_true',
                        help='Learn an additive correction to the frozen executor movement logits')
    parser.add_argument('--arms',nargs='+',choices=ARMS,default=list(ARMS))
    args = parser.parse_args()
    tr,te = (clips(args.data,s) for s in ('train','dev'))
    assert tr['step']==te['step']
    assert not {x[0] for x in tr['source']} & {x[0] for x in te['source']}
    train,dev = examples(tr),examples(te)
    for k in ('plan','visual','team'):
        x = train[k][train['mask']] if k=='visual' else train[k]
        mu,std = x.mean(0),x.std(0).clamp_min(.01)
        for d in (train,dev):
            d[k] = ((d[k]-mu)/std).clamp(-8,8)
    use = dev['mask']
    groups = dev['series'][:,None].expand_as(use)[use]
    results = dict(original=metrics(dev['original'][use],dev['keys'][use]))
    record = dict(step=te['step'],train_clips=len(tr['source']),dev_clips=len(te['source']),
                  train_series=len(tr['series'].unique()),train_actions=int(train['mask'].sum()),
                  dev_actions=int(use.sum()),epochs=args.epochs,seeds=args.seeds,
                  residual=args.residual,arms={})
    print(record)
    for name in args.arms:
        c = ARMS[name]
        scores,per_seed,forecast = [],[],[]
        for seed in range(args.seeds):
            net = fit(c,train,seed+69,args.epochs,args.residual)
            rows,err = evaluate(net,dev,args.residual)
            scores.append(rows)
            forecast.append(err)
            per_seed.append({k:float(v.mean()) for k,v in rows['normal'].items()})
        agg = {mode:average([s[mode] for s in scores]) for mode in rows}
        results[name] = agg['normal']
        record['arms'][name] = dict(config=vars(c),params=sum(p.numel() for p in net.parameters()),
            seeds=per_seed,forecast=forecast,interventions=compare('normal',agg,groups))
        record['vs_held'] = compare('held' if 'held' in results else 'original',results,groups)
        print(name,{k:round(float(v.mean()),5) for k,v in results[name].items()},
              {k:round(float((v['ce']-results[name]['ce']).mean()),5) for k,v in agg.items()})
        for x,y in [('dense32','held_aux'),('dense80','dense32'),('read80','read32'),
                    ('read80_memory','read_memory'),('read32','dense32'),
                    ('read_memory','read32'),('dense_memory','dense32'),
                    ('dense_memory','held_memory'),('read_memory','dense_memory'),
                    ('read_memory','held_memory'),('wide_memory','read_memory'),
                    ('held_memory','held_aux'),('indexed','held'),('dense32','indexed'),
                    ('dense_memory','sparse_memory'),('dense_memory','indexed_memory'),
                    ('indexed_memory','held_memory_noaux'),
                    ('read_memory','original'),('held_memory','original'),
                    ('dense_memory','original'),('read80_memory','original'),
                    ('vision_memory','original'),('dense_memory','vision_memory'),
                    ('read80_memory','held_memory')]:
            if x in results and y in results:
                record[x+'_vs_'+y] = compare(y,{y:results[y],x:results[x]},groups)['scores'][x]
        args.out.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
