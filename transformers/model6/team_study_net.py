"""Interchangeable ablation components for the two-rate squad policy."""
import math
import torch
from torch import nn
import torch.nn.functional as F

from . import quick_sensory as qs
from .squad69 import Model, LARGE
from .squad7 import Model7


class AttentionGate(nn.Module):
    """Query-dependent scaling just before the attention output projection."""
    def __init__(self,block,channel):
        super().__init__()
        self.block = block
        self.channels = block.c.width if channel else block.c.heads
        self.project = nn.Linear(block.c.width,self.channels,bias=False)

    def forward(self,x,*args):
        layer = self.block
        out = layer.attend(x,*args)
        gate = self.project(layer.norm(x)).sigmoid()
        out = out.unflatten(-1,(self.channels,-1))*gate.unsqueeze(-1)
        return layer.finish(x,out.flatten(-2))


class Routing(nn.Module):
    def __init__(self,width,k=4):
        super().__init__()
        self.control = nn.Sequential(nn.RMSNorm(width),nn.Linear(width,32,bias=False),
                                     nn.SiLU(),nn.Linear(32,2,bias=False))
        self.base = nn.Parameter(torch.randn(k,2)*.2)

    def forward(self,x):
        logits = self.control(x)+self.base
        read,write = logits.unbind(-1)
        return (read.softmax(-1)[...,None]*x).sum(-2),2*write.sigmoid()[...,None]


class BranchBlock(nn.Module):
    """Four streams, shared attention and FFN. Initial read weights sum to one."""
    def __init__(self,block):
        super().__init__()
        self.block = block
        self.attn_mix = Routing(block.c.width)
        self.ff_mix = Routing(block.c.width)

    def forward(self,x,*args):
        l = self.block
        y,w = self.attn_mix(x)
        x = x+w*l.proj(l.attend(y,*args)).unsqueeze(-2)
        y,w = self.ff_mix(x)
        a,b = l.up(y).chunk(2,-1)
        return x+w*l.down(F.silu(a)*b).unsqueeze(-2)


class SwiGLU(nn.Module):
    def __init__(self,d,inner,out):
        super().__init__()
        self.inp = nn.Linear(d,inner*2)
        self.out = nn.Linear(inner,out)

    def forward(self,x):
        a,b = self.inp(x).chunk(2,-1)
        return self.out(F.silu(a)*b)


class DeepWave(nn.Module):
    """Larger waveform CNN with a residual temporal mixer over the 24 positions."""
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(2,96,32,8),nn.SiLU(),
                                  nn.Conv1d(96,192,5,2),nn.SiLU(),
                                  nn.Conv1d(192,192,5,4),nn.SiLU())
        self.mix = nn.Sequential(nn.GroupNorm(12,192),nn.Conv1d(192,192,3,padding=1),
                                 nn.SiLU(),nn.Conv1d(192,192,3,padding=1))
        self.out = nn.Conv1d(192,96,1)

    def forward(self,x):
        # 1600 -> 197 -> 97 -> 24. Last window ends at sample 1599.
        y = self.stem(x*32)
        return self.out(y+self.mix(y))


class Spectral(nn.Module):
    """Stereo log magnitude and cross-spectrum phase. All windows end before the action."""
    def __init__(self):
        super().__init__()
        i = torch.arange(128,dtype=torch.float64)
        phase = i[None]*i[1:65,None]*(2*math.pi/128)
        weights = torch.cat((phase.cos(),-phase.sin()))*torch.hann_window(128)
        self.register_buffer('fourier',weights.float()[:,None])
        self.project = nn.Sequential(nn.Conv1d(4*64,192,1),nn.SiLU(),
                                     nn.Conv1d(192,192,3,padding=1),nn.SiLU(),nn.Conv1d(192,96,1))

    def forward(self,x):
        with torch.autocast(x.device.type,enabled=False):
            spec = F.conv1d(x.float().reshape(-1,1,1600),self.fourier,stride=64)
            a,b = spec.unflatten(0,(-1,2)).chunk(2,2)
            m = (a.square()+b.square()+1e-8).sqrt()
            re = a[:,0]*a[:,1]+b[:,0]*b[:,1]
            im = b[:,0]*a[:,1]-a[:,0]*b[:,1]
            denom = m[:,0]*m[:,1]+1e-5
            feat = torch.cat((torch.log1p(40*m).flatten(1,2),re/denom,im/denom),1)
        return self.project(feat)


class StereoLevel(nn.Module):
    """Reserve four channels for observable stereo cues in each overlapping 128-sample window."""
    def __init__(self,wave):
        super().__init__()
        self.wave = wave

    def forward(self,x):
        y = self.wave(x)
        with torch.autocast(x.device.type,enabled=False):
            e = F.avg_pool1d(x.float().square(),128,64)
            log = torch.log1p(1e6*e)
            ratio = (log[:,1:]-log[:,:1])/4.
            side = (e[:,1:]-e[:,:1])/(e.sum(1,keepdim=True)+1e-6)
            cues = torch.cat([log/6.,ratio,side],1)
        return torch.cat([y[:,:92],cues.to(y.dtype)],1)


def weights(scores,null=None):
    if null is None:
        return scores.softmax(-1)
    # A head can abstain even if all cell values are nonzero. Center the initial
    # null score on the log of the available key count for both modalities.
    empty = (null+math.log(scores.size(-1)))[None,:,None].expand(len(scores),-1,1)
    return torch.cat((scores,empty),-1).softmax(-1)[...,:-1]


class Study(qs.Sensory):
    def __init__(self,base,tag):
        super().__init__(base,'direct')
        self.arm = tag
        self.opts = opts = set(tag.split('_'))
        assert opts <= set('direct pooled null xy boost head channel glu branch wide max silent deep spec hold '
                           'classic vgate localgate teamgate mono audiogain level sink slim solo flat'.split()),opts
        self.max_pool = 'max' in opts
        self.personal = 'solo' in opts
        if 'slim' in opts:
            from dataclasses import replace
            self.planner.layers = self.planner.layers[:3]
            self.planner.config = replace(self.planner.config,layers=3)
        if 'sink' in opts:
            for block in [*self.trunk.blocks,*self.planner.layers]:
                block.silent_key = nn.Parameter(torch.randn(1,block.c.kv,1,block.c.dim))
        # Construct independent replacements without perturbing shared initialization.
        if 'null' in opts:
            self.empty = nn.Parameter(torch.zeros(2,4))
        if 'xy' in opts:
            self.where = nn.Linear(20,96,bias=False)
            self.register_buffer('screen',(self.image.centers-torch.tensor([160.,120.]))/16)
        if 'classic' in opts:
            from .squad69 import Read
            self.detail = Read()
            self.detail.query = nn.Sequential(nn.LayerNorm(320),nn.Linear(320,128))
            self.detail.kv = nn.Linear(96,64)
        if 'vgate' in opts:
            self.vgate = nn.Linear(320,8)
        if 'wide' in opts:
            self.sem[1] = nn.Linear(384,192)
            self.fuse = nn.Linear(272,96)
        if 'head' in opts or 'channel' in opts:
            for blocks,exclude in ((self.trunk.blocks,'teamgate'),(self.planner.layers,'localgate')):
                if exclude not in opts:
                    for i,b in enumerate(blocks):
                        blocks[i] = AttentionGate(b,'channel' in opts)
        if 'branch' in opts:
            assert not opts & {'channel','head'}
            self.planner.branches = 4
            for i,b in enumerate(self.planner.layers):
                self.planner.layers[i] = BranchBlock(b)
        if 'glu' in opts:
            self.body = nn.Sequential(SwiGLU(512,192,192),nn.SiLU(),nn.Linear(192,60))
            self.v7.delta = SwiGLU(128,176,128)
            nn.init.zeros_(self.v7.delta.out.weight)
            nn.init.zeros_(self.v7.delta.out.bias)
        if 'deep' in opts:
            self.audio = DeepWave()
        if 'spec' in opts:
            self.audio = Spectral()
        if 'level' in opts:
            self.audio = StereoLevel(self.audio)
        for module in (self.extra,self.score if self.max_pool else None,
                       self.vkv if opts & {'classic','pooled'} else None,
                       self.position if opts & {'classic','pooled'} else None):
            if module is not None:
                module.requires_grad_(False)

    def encode(self,rgb,p,m,local,pcm):
        if 'silent' in self.opts or self.mode=='mute':
            pcm = torch.zeros_like(pcm)
        elif 'mono' in self.opts or self.mode=='mono':
            pcm = pcm.mean(1,keepdim=True).expand_as(pcm)
        elif self.mode=='ears':
            pcm = pcm.flip(1)
        if 'audiogain' in self.opts:
            pcm = pcm*32
        x,v,d,aux = super().encode(rgb,p,m,local,pcm)
        if 'silent' in self.opts:
            x = torch.cat((x[:,:12],torch.zeros_like(x[:,12:])),1)
        return x,v,d,aux

    def act(self,h,z,v,d,aux,valid):
        if 'flat' in self.opts:
            z = torch.zeros_like(z)
        s = self.state(h)
        c = torch.cat([s,z],-1)
        q = self.query(c).view(-1,4,24)
        opts = self.opts
        def read(kv,which):
            k,val = kv.view(len(kv),-1,2,4,24).unbind(2)
            if not opts & {'null','xy','boost'}:
                return F.scaled_dot_product_attention(q[:,:,None],k.transpose(1,2),val.transpose(1,2)).flatten(1)
            scores = torch.einsum('nhc,nkhc->nhk',q,k).float()/math.sqrt(24)
            if 'boost' in opts and which==0:
                scores = scores+4*aux[:,None,:,0]
            w = weights(scores,self.empty[which] if 'null' in opts else None)
            out = torch.einsum('nhk,nkhc->nhc',w.to(val.dtype),val).flatten(1)
            if 'xy' in opts and which==0:
                pos = self.screen+.5*aux[...,1:3]
                spatial = torch.cat((pos,aux[...,3:],aux[...,:1],torch.ones_like(aux[...,:1])),-1)
                out = out+self.where((w@spatial).flatten(1))
            return out
        if 'pooled' in opts:
            visual = sound = s.new_zeros(len(s),96)
        else:
            if 'classic' in opts:
                visual = self.detail(c,v,aux)
            else:
                visual = read(self.vkv(v+self.position(self.xy)),0)
            sound = read(self.akv(d+self.age),1).masked_fill(~valid[:,None],0.)
            if 'vgate' in opts:
                vg,ag = self.vgate(c).sigmoid().chunk(2,-1)
                visual = (visual.view(-1,4,24)*vg[...,None]).flatten(1)
                sound = (sound.view(-1,4,24)*ag[...,None]).flatten(1)
            if self.mode=='no_visual':
                visual = torch.zeros_like(visual)
            if 'silent' in opts or self.mode=='no_sound':
                sound = torch.zeros_like(sound)
        executor = torch.cat([s,visual,sound,z],-1)
        p = self.body(executor).float().view(-1,4,15)
        if hasattr(self,'combat'):
            p = self.combat(executor,aux,self.image,p)
        if self.mode=='cool':
            p = torch.cat((p[...,:2],2*p[...,2:8],p[...,8:]),-1)
        return p


def build(tag,seed):
    if tag in ('legacy','archive'):
        net = qs.build('legacy',seed)
        if tag=='archive':
            del net.trunk.audio
        return net
    torch.manual_seed(seed)
    base = Model7('B',Model(LARGE).state_dict())
    base.static_executor()
    base.enable_stereo()
    return Study(base,tag)
