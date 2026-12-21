"""Independent, identically seeded interventions on the 6.7 training cache."""
import json
from pathlib import Path
import time

import torch
from torch import nn
from .executor_data import write
from .rl_single import restore
from .rl_single_fit import distill
from .rl_squad65 import BASE
from .rl_squad67 import SOURCE,optim
from .rl_squad68_data import OUT
from .slow_report import load
from .squad66 import Joint
from .squad67 import TeamPolicy,imitation
from .squad68 import Hybrid, ARMS, interval_loss

ROOT = OUT.parent


def pack(split):
    # Allocate once per field. Avoid a second copy of the ~10 GB training sample.
    files = sorted(OUT.glob(split+'*.pt'))
    n = sum(len(load(f)[0]) for f in files)
    data = [v.new_empty((n,*v.shape[1:]),device='cuda') for v in load(files[0])]
    j = 0
    for f in files:
        row = load(f)
        k = j+len(row[0])
        for a,b in zip(data,row,strict=True):
            a[j:k].copy_(b)
        j = k
    return data


@torch.no_grad()
def replay_examples():
    ref = Joint('joint').cuda().eval()
    ref.load_state_dict(load(SOURCE)['net'])
    rows = []
    paths = sorted((ROOT/'replay').glob('*_dm_680100.pt'))
    if len(paths)!=4:
        raise ValueError('missing dedicated simulator replay')
    for f in paths:
        item = load(f)
        x,m,b = (item[k].cuda() for k in ('x','live','fresh'))
        # Split the 60 s match into five independent 12 s sequences.
        def windows(a):
            return a.unflatten(2,(5,192)).transpose(1,2).flatten(0,1)
        x,m,b = map(windows,(x,m,b))
        target = ref(x,m,b)[0]
        rows.append((x,m,b,target))
    return [torch.cat(a) for a in zip(*rows)]


@torch.no_grad()
def validate(net,dev):
    net.eval()
    totals = []
    for group in zip(*(x.split(8) for x in dev)):
        x,pose,actions,mask,live = group
        _,stats,p,_ = imitation(net,group,return_policy=True)
        q = net(x,live,shuffle=True)[0]
        def match(v):
            pred = torch.stack([z.argmax(-1) for z in v[...,0,2:8].split(3,-1)],-1)
            valid = mask & (actions[...,0,2:4]<3).all(-1)
            return ((pred==actions[...,0,2:4]).all(-1)&valid).sum()/valid.sum().clamp_min(1)
        v = p[mask][...,:2].sum(-2)
        totals.append(torch.stack([stats[1],stats[7],stats[9],match(p)-match(q),
                                   16*v.norm(dim=-1).mean(),mask.sum()]))
    table = torch.stack(totals)
    values = (table[:,:-1]*table[:,-1:]).sum(0)/table[:,-1].sum()
    return dict(zip(('bc','move','route15','plan_gap','raw'),values.tolist()))


def model(name):
    result = Hybrid(ARMS[name])
    result.arm = name
    return result


def fit(name,train,dev,examples,teacher,epochs):
    torch.manual_seed(6800)
    net = model(name)
    cfg = net.recipe
    source = TeamPolicy(load(SOURCE)['net'])
    if cfg.start=='final':
        source.load_state_dict(load(Path('/out/squad67night/rl_final.pt'))['net'])
    if cfg.start=='bridge':
        # Keep the newer joint planner and forecast, restore the original fast path.
        joint = load(Path('/out/squad67night/rl_final.pt'))['net']
        source.load_state_dict({k:v for k,v in joint.items() if k.split('.')[0] in
                                ('planner','slow','near','routes','choose','detail')},strict=False)
    missing,extra = net.load_state_dict(source.state_dict(),strict=False)
    assert not extra and all(k.startswith(('move_prior.','transitions.','waypoints.')) for k in missing)
    if cfg.protect_local:
        net.spatial.requires_grad_(False)
    if cfg.lock:
        for module in (net.body,net.spatial,net.visual,net.action):
            module.requires_grad_(False)
    net.cuda()
    opt = optim(net)
    if cfg.keys:
        keys = set(net.transitions.parameters())
        for g in opt.param_groups:
            g['params'] = [p for p in g['params'] if p not in keys]
        opt.add_param_group(dict(params=list(net.transitions.parameters()),peak=.0007,weight_decay=.01))
    for g in opt.param_groups:
        g['peak'] *= 1.5
    n = len(train[0])
    step = 0
    total = epochs*((n+7)//8)
    start = time.monotonic()
    history = []
    rng = torch.Generator(device='cuda').manual_seed(6801)
    simrng = torch.Generator(device='cuda').manual_seed(6802)
    for epoch in range(epochs):
        net.train()
        for ids in torch.randperm(n,device='cuda',generator=rng).split(8):
            step += 1
            for g in opt.param_groups:
                g['lr'] = g['peak']*min(1.,step/60.,.15+4*(total-step)/total)
            opt.zero_grad(set_to_none=True)
            data = [v[ids] for v in train]
            loss,stats,p,z = imitation(net,data,teacher,cfg.retain,return_policy=True)
            loss += interval_loss(p,z,data[2],data[3],net)
            if cfg.keys:
                loss += net.transitions.loss(p,data[2],data[3])
            if cfg.replay:
                sid = torch.randint(len(examples[0]),(4,),device='cuda',generator=simrng)
                x,m,b,y = (v[sid] for v in examples)
                pred = net(x,m,b)[0]
                if cfg.target=='camera':
                    loss += cfg.replay*3*nn.functional.smooth_l1_loss(pred[m][...,:2],y[m][...,:2],beta=.12)
                else:
                    loss += cfg.replay*distill(pred[m][None],y[m][None])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        row = dict(name=name,step=step,epoch=epoch+1,seconds=round(time.monotonic()-start,1),
                   **validate(net,dev))
        history.append(row)
        print('FIT',json.dumps(row,allow_nan=False),flush=True)
    write(ROOT/(name+'.pt'),dict(net=net.state_dict(),name=name,history=history,recipe=vars(cfg),
                                clips=n,labels=int(train[3].sum())))


def run(arms,epochs):
    if any((ROOT/(a+'.pt')).exists() for a in arms):
        raise FileExistsError(arms)
    torch.set_float32_matmul_precision('high')
    train,dev = pack('train'),pack('dev')
    teacher = restore(BASE).requires_grad_(False)
    examples = replay_examples()
    for name in arms:
        fit(name,train,dev,examples,teacher,epochs)
