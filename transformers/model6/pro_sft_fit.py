"""Supervised combat readout for Model 7. Control and interventions share the same backbone."""
import copy
import hashlib
import json
import time

import torch
from torch import nn
import torch.nn.functional as F

from .pro_sft import SOURCES,SEED,parent,path_for
from .quick_team import store

BATCH = 512
STEPS = 2000
ARMS = dict(A=(False,False),B=(False,True),C=(True,False),D=(True,True))


def digest(state):
    h = hashlib.sha256()
    for k,t in sorted(state.items()):
        h.update(k.encode())
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class Combat(nn.Module):
    """Reuse the fast 512 → 256 → 192 → 60 MLP. Add an optional spatial input."""
    def __init__(self,body,direct,mode='both'):
        super().__init__()
        self.body = copy.deepcopy(body).requires_grad_(True)
        self.mode = mode
        if direct:
            self.spatial = nn.Sequential(nn.Linear(3,96),nn.SiLU(),nn.Linear(96,256,bias=False))
            nn.init.zeros_(self.spatial[2].weight)
        self.register_buffer('center',torch.tensor([160.,120.]))

    def predict(self,x,point):
        hidden = self.body[0](x)
        if hasattr(self,'spatial'):
            code = torch.cat(((point[:,:2]-self.center)/16,point[:,2:3]),-1)
            hidden = hidden+self.spatial(code)
        for i in range(1,len(self.body)):
            hidden = self.body[i](hidden)
        return hidden.float().reshape(-1,4,15)

    def mix(self,base,combat,point,score):
        # Shared threshold from the earlier Model 7 bot-head probe. Preserve the
        # model's navigation, scope, jump, crouch and reload decisions by default.
        assert self.mode in ('both','mouse','trigger','keys')
        use = (score>0)[:,None,None]
        out = base.clone()
        if self.mode!='trigger':
            out[...,:2] = torch.where(use,combat[...,:2],base[...,:2])
        if self.mode!='mouse':
            out[...,13:14] = torch.where(use,combat[...,13:14],base[...,13:14])
        if self.mode=='keys':
            close = use & (point[:,2]<=.15)[:,None,None]
            out[...,2:8] = torch.where(close,combat[...,2:8],base[...,2:8])
        return out

    def forward(self,x,aux,image,base):
        # The only target input at deployment is the model's own image prediction.
        score,index = aux[...,0].max(-1)
        item = aux.gather(1,index[:,None,None].expand(-1,1,4)).squeeze(1)
        xy = image.centers[index]+image.stride*item[:,1:3]
        point = torch.cat((xy,item[:,3:]),-1)
        return self.mix(base,self.predict(x,point),point,score)


def install(net,path,meta,mode='both'):
    saved = torch.load(path,weights_only=True,map_location='cpu')
    assert saved['parent']==meta and saved['body']==digest(net.body.state_dict())
    assert digest(saved['combat'])==saved['digest']
    head = Combat(net.body,saved['direct'],mode)
    head.load_state_dict(saved['combat'],strict=True)
    net.combat = head.requires_grad_(False).eval()
    return net.to(net.image.centers.device)


def dataset(meta,held):
    rows = []
    for name,i in SOURCES:
        if (i==0)!=held:
            continue
        row = torch.load(path_for(name,i,meta['step']),map_location='cpu',weights_only=True,mmap=True)
        assert row['parent']==meta['sha256'] and row['shard']==i and row['source']==name
        use = (row['target'][...,3]>0) & (row['ticks']>0)
        x,det,truth,a,r,ticks = [row[k][use].float() for k in
            ('features','detector','target','actions','reward','ticks')]
        target = torch.cat([truth[:,:2],(truth[:,2:3].clamp_min(1)/512).log2()],-1)
        rows.append((x,det,target,a,r,ticks,torch.full_like(r,name=='visual_ffa01',dtype=torch.bool)))
    result = tuple(torch.cat(t).cuda() for t in zip(*rows,strict=True))
    assert all(v.isfinite().all() for v in result)
    assert result[0].size(1)==512 and result[3].shape[1:]==(4,11)
    assert (result[5]<=4).all() and (result[4]>=0).all() and (result[4]<=1).all()
    return result


def loss(logits,actions,ticks):
    mask = torch.arange(4,device=ticks.device)<ticks[:,None]
    error = (logits[...,:2]-actions[...,:2])*mask[...,None]
    mouse = F.smooth_l1_loss(error,torch.zeros_like(error),beta=.25,reduction='sum')
    drift = error.sum(1).abs().sum()
    fire = F.binary_cross_entropy_with_logits(logits[...,13],actions[...,9],reduction='none')
    movement = logits[...,2:8].reshape(-1,3)
    y = actions[...,2:4].long()
    ce = F.cross_entropy(movement,y.masked_fill(~mask[...,None]|(y>=3),-1).flatten(),
                         ignore_index=-1,reduction='sum')
    return (mouse+.5*drift+.6*(fire*mask).sum()+.25*ce)/mask.sum().clamp_min(1)


@torch.no_grad()
def probe(net,head,data):
    x,det,target,a,_,ticks,_ = data
    valid = torch.arange(4,device=x.device)<ticks[:,None]
    base = net.body(x).view(-1,4,15)
    out = {}
    use = det[:,3]>0
    out['detector_on'] = use.float().mean().item()
    out['match8'] = ((det[:,:2]-target[:,:2]).norm(dim=-1)<=8).float().mean().item()
    far = (target[:,:2]-head.center).norm(dim=-1)>16
    for name,c in [('parent',base),('labels',head.predict(x,target)),
                   ('estimated',head.mix(base,head.predict(x,det),det,det[:,3])),
                   ('shuffled',head.mix(base,head.predict(x,det.roll(1,0)),det,det[:,3]))]:
        residual = ((c[...,:2]-a[...,:2])*valid[...,None]).sum(1).norm(dim=-1)
        buttons = F.binary_cross_entropy_with_logits(c[...,13],a[...,9],reduction='none')
        out[name] = dict(net_error=float(residual.mean()),outside16=float(residual[far].mean()),
                         trigger_bce=float(buttons[valid].mean()))
    return out


def train(root,arm,smoke,*,parent_step=326,phases=2):
    direct,weighted = ARMS[arm]
    steps = 4 if smoke else STEPS
    net,meta = parent(parent_step)
    body = digest(net.body.state_dict())
    torch.manual_seed(SEED)
    head = Combat(net.body,direct).cuda()
    net.body.cuda()
    data,held = dataset(meta,False),dataset(meta,True)
    x,det,point,a,reward,ticks,perturbed = data
    assert len(x)==68018 and len(held[0])==15422
    with torch.no_grad():
        torch.testing.assert_close(head.predict(x[:BATCH],point[:BATCH]),
                                   net.body(x[:BATCH]).view(-1,4,15),rtol=0,atol=0)
    root.mkdir(exist_ok=True,parents=True)
    cfg = dict(arm=arm,parent=meta,body=body,direct=direct,weighted=weighted,seed=SEED,
               train=len(x),dev=len(held[0]),batch=BATCH,steps_per_phase=steps)
    print(json.dumps(cfg),flush=True)
    metrics = []
    for phase in range(phases):
        # Match the older two-stage fit. First cover both datasets, then revisit
        # the same perturbed subset, changing only the sampling probability.
        weight = torch.ones_like(reward)
        if phase:
            weight = perturbed.float()*(1+(400 if weighted else 0)*reward)
        # CUDA multinomial produced different IDs across devices with identical seeds.
        g = torch.Generator().manual_seed(SEED+phase)
        ids = torch.multinomial(weight.cpu().double(),steps*BATCH,replacement=True,
                                generator=g).view(steps,BATCH).cuda()
        start = time.monotonic()
        lr = .00045 if not phase else .00018
        opt = torch.optim.AdamW(head.parameters(),lr=lr,weight_decay=.01,fused=True)
        losses = []
        for step,ix in enumerate(ids.unbind(),1):
            opt.param_groups[0]['lr'] = lr*min(1.,step/60,.1+4*(steps-step)/steps)
            opt.zero_grad(set_to_none=True)
            value = loss(head.predict(x[ix],point[ix]),a[ix],ticks[ix])
            value.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            losses.append(value.detach())
            if step%500==0:
                print(arm,phase+1,step,float(torch.stack(losses[-500:]).mean()),flush=True)
        assessment = probe(net,head,held)
        state = head.state_dict()
        row = dict(phase=phase+1,draws=ids.numel(),distinct=ids.unique().numel(),
                   sample_hash=digest({'ids':ids}),reward=float(reward[ids].mean()),
                   fire=float((a[...,9].amax(-1)[ids]>0).float().mean()),
                   mean_loss=float(torch.stack(losses).mean()),seconds=time.monotonic()-start,
                   digest=digest(state),validation=assessment)
        print(json.dumps(row,allow_nan=False),flush=True)
        metrics.append(row)
        if not smoke:
            store(root/f'{arm}-{phase+1}.pt',dict(**cfg,metrics=metrics,combat=state,digest=row['digest']))
    if not smoke:
        (root/f'{arm}.json').write_text(json.dumps(dict(**cfg,metrics=metrics),indent=2,allow_nan=False)+'\n')


def run(args,root):
    if args.task=='train':
        train(root,'ABCD'[args.rank],args.smoke)
    else:
        from .pro_sft_eval import evaluate
        evaluate(args,root)
