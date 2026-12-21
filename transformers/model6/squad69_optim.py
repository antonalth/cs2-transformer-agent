"""setup2's hybrid optimizer and time-constant sweep, adapted to the policy modules."""
from collections import defaultdict
import math

import torch
from torch import nn


ARMS = {'A':(.0003,.54),'B':(.0003,.27),'C':(.0006,.54),'D':(.0006,.27)}


def recipe(arm,steps):
    peak,share = ARMS[arm]
    return dict(arm=arm,peak=peak,tau_share=share,steps=steps,wd=1/(peak*share*steps))


def warmup(peak,progress):
    return peak*(.1+.9*min(1.,progress))


def cooldown(peak,progress):
    # The 16 segments in setup2/wsd.py have equal spacing in sqrt(t).
    t = min(1.,max(0.,progress))
    i = min(15,int(math.sqrt(t)*16))
    s = (i+(256*t-i*i)/(2*i+1))/16
    return peak*(1.-s*(64/65))


def groups(net, *, legacy=False):
    # Keep the Q/K/V and SwiGLU blocks separate, including the unequal GQA blocks.
    layers = dict(net.named_modules())
    members = defaultdict(list)
    for name,p in net.named_parameters():
        if not p.requires_grad:
            continue
        parent,_,field = name.rpartition('.')
        module = layers[parent]
        head = parent in ('action','value','near','routes','choose','image.aux')
        if not legacy:
            # Model 7's executor ends in a Sequential. Match modules, including
            # shorter SwiGLU variants, without mistaking a hidden layer for a head.
            body = getattr(net,'body',None)
            head |= parent in ('detect','ally','v7.aux.2') or (
                isinstance(body,nn.Sequential) and module is body[-1]
                and isinstance(module,nn.Linear) and module.out_features==60)
        norm = isinstance(module,(nn.LayerNorm,nn.GroupNorm,nn.RMSNorm)) and field=='weight'
        hidden = p.ndim==2 and isinstance(module,(nn.Linear,nn.MultiheadAttention)) and not head
        split = None
        if hidden:
            if parent.endswith('.qkv'):
                c = layers[parent[:-4]].c
                split = (c.width,c.kv*c.dim,c.kv*c.dim)
            elif parent.endswith('.up.1') or parent.split('.')[-1]=='kv' or (
                    not legacy and (parent in ('vkv','akv') or parent.endswith('.inp') and
                                    type(layers[parent[:-4]]).__name__=='SwiGLU')):
                split = (p.shape[0]//2,)*2
        decay = norm or (p.ndim>=2 and not isinstance(module,nn.Embedding)
                         and name not in ('trunk.position','trunk.queries')) or (head and field=='bias')
        component = 'planner' if name.startswith(('planner.','slow.','detail.')) else (
            'vision' if name.startswith(('trunk.','image.','read.')) else 'executor')
        if not legacy:
            if name in ('trunk.ids','v7.clock','age','empty'):
                decay=False
            if name.startswith(('v7.','intent.','observation.')):
                component='planner'
            if name.startswith(('detect.','ally.','sem.','fuse.','mix.','local.','score.')):
                component='vision'
            if name.startswith(('audio.','sound.')):
                component='audio'
        members[component,hidden,split,decay,norm].append(p)
    return [dict(params=ps,component=key,muon=muon,split=split,decay=wd,target=float(norm))
            for (key,muon,split,wd,norm),ps in members.items()]


def orthogonalize(x):
    # Short axis first. Iterate in BF16, avoiding a large square Gram matrix.
    x = x.bfloat16()
    x = x/(x.norm(dim=(-2,-1),keepdim=True)+1e-7)
    for _ in range(5):
        a = x@x.mT
        b = torch.baddbmm(a,a,a,beta=-4.775,alpha=2.0315)
        x = torch.baddbmm(x,b,x,beta=3.4445)
    return x


class Hybrid(torch.optim.Optimizer):
    """Same scheduled LR in both parts. Frozen or entirely zero gradients leave state intact."""
    def __init__(self,net,cfg,*,legacy=False):
        self.peak = cfg['peak']
        super().__init__(groups(net,legacy=legacy),dict(lr=self.peak,weight_decay=cfg['wd'],momentum=.95,
                                          betas=(.9,.95),eps=1e-16,rms_scale=.2,capturable=True))

    @torch.no_grad()
    def step(self,lr,diagnose=False):
        if not (0<lr<=self.peak):
            raise ValueError('invalid scheduled LR')
        jobs = defaultdict(list)
        stats = defaultdict(list)
        def apply(p,g,delta,decay):
            p.mul_(1.-decay)
            if g['target']:
                p.add_(decay)
            p.add_(delta)
            if diagnose:
                stats[g['component']].append(torch.stack((p.norm(),p.grad.norm(),delta.norm(),p.abs().amax())))
        for group in self.param_groups:
            group['lr'] = lr
            wd = group['weight_decay']*lr/self.peak if group['decay'] else 0.
            ps = [p for p in group['params'] if p.grad is not None]
            if not ps:
                continue
            active = torch._foreach_sign(torch._foreach_norm([p.grad for p in ps],math.inf))
            for p,on in zip(ps,active):
                decay = on*(lr*wd)
                state = self.state[p]
                grad = p.grad
                if group['muon']:
                    if not state:
                        state['momentum_buffer'] = torch.zeros_like(p)
                    mu = group['momentum']
                    buf = state['momentum_buffer']
                    buf.mul_(1.-on*(1.-mu)).add_(grad)
                    direction = grad.add(buf,alpha=mu)
                    chunks = group['split'] or (p.size(0),)
                    for w,x,dw in zip(p.split(chunks),direction.split(chunks),grad.split(chunks),strict=True):
                        tall = x.size(0)>x.size(1)
                        if tall:
                            x = x.T
                        jobs[tuple(x.shape)].append((w,x,tall,on,decay,group,dw))
                else:
                    if not state:
                        state.update(exp_avg=torch.zeros_like(p),exp_avg_sq=torch.zeros_like(p),
                                     step=p.new_zeros(()))
                    m,v = state['exp_avg'],state['exp_avg_sq']
                    b1,b2 = group['betas']
                    t = state['step'].add_(on).clamp_min(1.)
                    m.lerp_(grad,on*(1-b1))
                    v.mul_(1.-on*(1-b2)).addcmul_(grad,grad,value=1-b2)
                    delta = m*(-lr*on/(1-b1**t))/(v.sqrt()/(1-b2**t).sqrt()+group['eps'])
                    apply(p,group,delta,decay)

        for (_,n),items in jobs.items():
            # Limit temporary storage on the 32 GB GPUs.
            for start in range(0,len(items),16):
                part = items[start:start+16]
                y = orthogonalize(torch.stack([x[1] for x in part]))
                for (w,_,tall,on,decay,group,dw),o in zip(part,y,strict=True):
                    if tall:
                        o = o.T
                    delta = o.float()*(on*(-lr*group['rms_scale']*math.sqrt(n)))
                    w.mul_(1.-decay).add_(delta)
                    if diagnose:
                        stats[group['component']].append(torch.stack((w.norm(),dw.norm(),delta.norm(),w.abs().amax())))
        if diagnose:
            def summarize(values):
                x = torch.stack(values)
                return torch.cat((x[:,:3].norm(dim=0),x[:,3].amax().reshape(1))).tolist()
            return {k:summarize(v) for k,v in stats.items()}
