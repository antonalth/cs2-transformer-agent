"""Short-run version of the proposed shared sensory encoder and joint policy."""
import torch
from torch import nn
import torch.nn.functional as F

from .policy import Config, Block
from .squad66 import boundaries
from .squad69 import Model, LARGE
from .squad7 import Model7, select_plan

ARMS = ('legacy','pooled','direct','biased')


def build(arm, seed):
    # Identical random CNN, joint planner and forecast head across all arms.
    # No trained game weights, including in the legacy control.
    torch.manual_seed(seed)
    base = Model7('B',Model(LARGE).state_dict())
    base.static_executor()
    base.enable_stereo()
    if arm=='legacy':
        return base
    return Sensory(base,arm)


class Player(nn.Module):
    def __init__(self):
        super().__init__()
        cfg = Config(width=192,heads=6,kv=6,ff=576,layers=2,context=16)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(2))
        self.register_buffer('freq',10000**(-torch.arange(0,32,2).float()/32))
        self.ids = nn.Parameter(torch.randn(13,192)*.02)

    def new_cache(self,n,dtype):
        opts = dict(device=self.freq.device)
        return (torch.zeros(2,2,n,6,208,32,dtype=dtype,**opts),
                torch.zeros(n,dtype=torch.long,**opts),
                torch.zeros(n,208,dtype=torch.bool,**opts))

    def step(self,x,fresh,cache):
        kv,count,valid = cache
        count.masked_fill_(fresh,0)
        valid.masked_fill_(fresh[:,None],False)
        i = torch.arange(13,device=x.device)
        at = (count[:,None]%16)*13+i
        valid.scatter_(1,at,(i<12) | ~fresh[:,None])
        a = count[:,None,None,None]*self.freq
        cs,sn = a.cos(),a.sin()
        x = x+self.ids
        for layer,bank in zip(self.blocks,kv.unbind(),strict=True):
            x = layer(x,cs,sn,valid[:,None,None],bank,at)
        count.add_(1)
        return x.masked_fill((fresh[:,None] & (i==12))[...,None],0.).flatten(1)

    def forward(self,x,fresh,live,*,frame_only=False):
        b,t = live.shape
        x = (x+self.ids).flatten(1,2)
        frame = torch.arange(t,device=x.device)
        starts = (frame*fresh.long()).cummax(-1).values
        past = torch.maximum(starts,frame-15)
        if frame_only:
            past = frame.expand_as(starts)
        valid = live[...,None] & ((torch.arange(13,device=x.device)<12) | ~fresh[...,None])
        allowed = ((frame>=past[:,:,None]) & (frame[None,:]<=frame[:,None]))
        mask = allowed.repeat_interleave(13,1).repeat_interleave(13,2) & valid.flatten(1)[:,None]
        angle = (frame-starts).repeat_interleave(13,1)[:,None,:,None]*self.freq
        cs,sn = angle.cos(),angle.sin()
        for layer in self.blocks:
            x = layer(x,cs,sn,mask[:,None])
        return x.view(b,t,13,192).masked_fill(~valid[...,None],0)


class Sensory(nn.Module):
    forecast7 = Model7.forecast7
    losses = Model7.losses
    long = False

    def __init__(self, base, arm):
        super().__init__()
        self.arm = arm
        self.mode = 'normal'
        self.trunk = Player()
        self.image = base.image
        del self.image.aux, self.image.fuse, self.image.norm
        self.planner = base.planner
        self.v7 = base.v7
        for name in ('slot','query','spatial','condition','kv','pool','last','memory','residual','region','modulate'):
            delattr(self.v7,name)
        self.sem = nn.Sequential(nn.LayerNorm(384),nn.Linear(384,48))
        self.fuse = nn.Linear(128,96)
        self.local = nn.Conv2d(96,96,3,padding=1,groups=96).to(memory_format=torch.channels_last)
        self.mix = nn.Sequential(nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,96))
        self.detect = nn.Linear(96,4)
        self.score = nn.Linear(96,1,bias=False)
        self.audio = base.trunk.audio[:4]
        self.sound = nn.Linear(384,192)
        self.state = nn.Sequential(nn.LayerNorm(2496),nn.Linear(2496,192))
        self.observation = nn.Sequential(nn.LayerNorm(2496),nn.Linear(2496,1024),nn.LayerNorm(1024))
        self.intent = nn.Linear(1024,128)
        self.query = nn.Linear(320,96)
        self.vkv = nn.Linear(96,192)
        self.akv = nn.Linear(96,192)
        self.position = nn.Linear(2,96,bias=False)
        self.age = nn.Parameter(torch.randn(24,96)*.02)
        self.register_buffer('xy',self.image.centers/torch.tensor([160,120])-1.)
        self.body = nn.Sequential(nn.Linear(512,256),nn.SiLU(),nn.Linear(256,192),nn.SiLU(),nn.Linear(192,60))
        self.extra = nn.Linear(4,96,bias=False)

    def visual_map(self,rgb,p,m,local):
        n = len(rgb)
        image = self.image
        x = image.project((rgb.movedim(-1,1).float()-127.5)/64)
        tint = image.tint(x[:,:,-2:,13:27].mean((-1,-2)))
        fine = image.map(x*(1+tint[:,:,None,None])).movedim(1,-1).reshape(n,1200,64)
        sem = self.sem(p).view(n,15,20,-1).movedim(-1,1)
        sem = F.interpolate(sem,scale_factor=2.,mode='bilinear',align_corners=False)
        fields = (sem.flatten(2).transpose(1,2),fine,local.flatten(1,2),
                  m[:,None,-8:].to(fine.dtype).expand(-1,1200,-1),
                  self.xy.to(fine.dtype).expand(n,-1,-1))
        v = self.fuse(torch.cat(fields,-1)).view(n,30,40,96)
        v = v+self.mix(self.local(v.movedim(-1,1)).movedim(1,-1))
        return v

    def encode(self,rgb,p,m,local,pcm):
        n = len(rgb)
        v = self.visual_map(rgb,p,m,local)
        cells = v.view(n,3,10,4,10,96).transpose(2,3).reshape(n,12,100,96)
        if getattr(self,'max_pool',False):
            selected = cells.amax(2)
        else:
            score = self.score(cells).squeeze(-1).float().softmax(-1).to(v.dtype)
            selected = (score[...,None]*cells).sum(2)
        pooled = torch.cat((cells.mean(2),selected),-1)
        d = self.audio(pcm).transpose(1,2)
        a = self.sound(d.reshape(n,4,6,96).mean(2).flatten(1))
        v = v.view(n,1200,96)
        return torch.cat((pooled,a[:,None]),1),v,d,self.detect(v).float()

    def plans(self,h,alive,reset,cache=None,offset=0):
        joint = self.mode!='personal' and not getattr(self,'personal',False)
        y = self.planner(self.observation(h),alive,reset,joint,cache,offset)
        base = self.intent(y).unsqueeze(-2)
        return base+self.v7.delta(base+self.v7.clock)

    def act(self,h,z,v,d,aux,valid):
        s = self.state(h)
        q = self.query(torch.cat([s,z],-1)).view(-1,4,1,24)
        def read(kv,bias=None):
            k,value = kv.view(len(kv),-1,2,4,24).unbind(2)
            return F.scaled_dot_product_attention(q,k.transpose(1,2),value.transpose(1,2),
                                                  attn_mask=bias).flatten(1)
        if self.arm=='pooled':
            visual = sound = s.new_zeros(len(s),96)
        else:
            bias = None
            features = v+self.position(self.xy)
            if self.arm=='biased':
                features = features+self.extra(aux)
                bias = (4*aux[...,0])[:,None,None,:]
            visual = read(self.vkv(features),bias)
            sound = read(self.akv(d+self.age)).masked_fill(~valid[:,None],0.)
            if self.mode=='no_visual':
                visual = torch.zeros_like(visual)
            if self.mode=='no_sound':
                sound = torch.zeros_like(sound)
        p = self.body(torch.cat([s,visual,sound,z],-1)).float().view(-1,4,15)
        if self.mode=='cool':
            p = torch.cat((p[...,:2],2*p[...,2:8],p[...,8:]),-1)
        return p

    def forward(self,data):
        live, fresh = data['live'], data['fresh']
        w, seats, t = live.shape
        pcm = data['pcm']
        tail = pcm.roll(1,0)[:,:,-100:].masked_fill(fresh.flatten()[:,None,None],0.)
        pcm = torch.cat((tail,pcm),-1)
        x,v,d,aux = self.encode(data['rgb'],data['patches'],data['motion'],data['flow'],pcm)
        h = self.trunk(x.view(-1,t,13,192),fresh.flatten(0,1),live.flatten(0,1),
                       frame_only=self.mode=='frame_only').view(w,seats,t,-1)
        cut = boundaries(live,fresh)
        reset = F.pad(cut[:,:,:-7],(7,0),value=True).unflatten(2,(-1,8)).any(-1)
        plans = self.plans(h[:,:,::8],live[:,:,::8],reset)
        mode = 'hold' if 'hold' in getattr(self,'opts',()) and self.mode!='no_plan' else self.mode
        z,_ = select_plan(plans,cut,mode=mode)
        out = self.act(h.flatten(0,2),z.flatten(0,2),v,d,aux,~fresh.flatten())
        return out.view(w,seats,t,4,15),plans,aux


def predict(net,batch):
    if isinstance(net,Sensory):
        return net(batch)
    live,fresh = batch['live'],batch['fresh']
    w,s,t = live.shape
    def seq(key):
        return batch[key].unflatten(0,(w*s,t))
    sound = seq('pcm') if hasattr(net.trunk,'audio') else None
    f,aux = net.features(seq('rgb'),seq('patches'),seq('motion'),fresh.flatten(0,1),sound=sound)
    p,_,plans,_ = net.sequence(f.view(w,s,t,-1),live,fresh,None,None)
    return p.float(),plans,aux
