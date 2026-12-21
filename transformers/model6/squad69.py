"""Model 6.9. One executor. Current pixels, DINO patches, a sliding trunk and a joint plan."""
from dataclasses import replace

import torch
from torch import nn
import torch.nn.functional as F

from .dm_local import Local, grid
from .policy import Config, Policy
from .single import CHANNELS
from .squad65 import mean
from .squad66 import TeamMemory
from .squad67 import TeamPolicy, targets, team_cost
from .teacher import Chunk

ARMS = ('A','B','C','D')
# E adds the high-resolution read to B. F removes B's regional read.
# G keeps E's spatial paths and cuts the temporal stack from eight layers to two.
EXTRA = ('E','F','G')
WIDTH = 512
LARGE = 'G200'


class NextBlock(nn.Module):
    """Residual ConvNeXt block at stride 8, channels-last throughout."""
    def __init__(self,width=128):
        super().__init__()
        self.spatial = nn.Conv2d(width,width,7,padding=3,groups=width)
        self.ff = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,4*width),
                                nn.GELU(),nn.Linear(4*width,width))
        self.scale = nn.Parameter(torch.full((width,),.1))

    def forward(self,x):
        return x + (self.ff(self.spatial(x).movedim(1,-1))*self.scale).movedim(-1,1)


class Image(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.pixels = arm!='A'
        base = Local(context=True,pixels=self.pixels)
        self.stride = base.stride
        self.register_buffer('centers',grid(self.stride))
        self.project,self.tint = base.project,base.context
        self.map = base.spatial[:-1]
        if arm in ('C','D'):
            self.map = nn.Sequential(nn.Conv2d(64,128,1),*(NextBlock() for _ in range(6)),
                                     nn.Conv2d(128,64,1))
        # Frame-local normalization. No mixing across time, other players or batches.
        for m in self.modules():
            if isinstance(m,nn.Sequential):
                for i,layer in enumerate(m):
                    if isinstance(layer,nn.BatchNorm2d):
                        m[i] = nn.GroupNorm(8,layer.num_features)
        self.aux = nn.Conv2d(64,4,1)
        self.fuse = nn.Linear(256 if self.pixels else 64,384,bias=False)
        self.norm = nn.LayerNorm(384)
        self.to(memory_format=torch.channels_last)

    def forward(self,rgb,patches,mode):
        if self.pixels:
            x = self.project((rgb.movedim(-1,1).float()-127.5)/64)
            tint = self.tint(x[:,:,-2:,13:27].mean((-1,-2)))
            x = x*(1+tint[:,:,None,None])
        else:
            x = self.project(patches)*(1+self.tint(patches[:,286:294].mean(1,keepdim=True)))
            x = x.transpose(1,2).reshape(-1,96,15,20)
        dense = self.map(x)
        if mode=='swap_rgb' and self.pixels:
            dense = dense.roll(len(dense)//2,0)
        elif mode=='no_rgb' and self.pixels:
            dense = torch.zeros_like(dense)
        out = self.aux(dense).flatten(2).transpose(1,2).float()
        packed = F.pixel_unshuffle(dense,2) if self.pixels else dense
        local = self.fuse(packed.flatten(2).transpose(1,2))
        return self.norm(patches) + local, dense.flatten(2).transpose(1,2), out


class Read(nn.Module):
    """Four executor queries read the stride-8 map, with a learned no-contact option."""
    def __init__(self):
        super().__init__()
        self.query = nn.Sequential(nn.LayerNorm(WIDTH),nn.Linear(WIDTH,4*32))
        self.kv = nn.Linear(64,64)
        self.null = nn.Parameter(torch.zeros(4))
        self.register_buffer('xy',(grid(8)-torch.tensor([160,120]))/16)
        self.mix = nn.Sequential(nn.Linear(4*(32+5),128),nn.SiLU(),nn.Linear(128,96))

    def forward(self,h,dense,out):
        q = self.query(h).view(len(h),4,32)
        k,v = self.kv(dense).chunk(2,-1)
        scores = (q @ k.transpose(1,2)).float()/32**.5 + 4*out[...,0][:,None]
        weights = torch.cat((scores,self.null[None,:,None].expand(len(h),-1,1)),-1).softmax(-1)
        # Keep spatial coordinates and confidence in the values, with empty regions masked softly.
        pos = self.xy + .5*out[...,1:3]
        values = torch.cat((v.float(),pos,out[...,3:],out[...,:1],torch.ones_like(out[...,:1])),-1)
        return self.mix((weights[:,:,:-1] @ values).flatten(1)).float()


def temporal_mask(fresh,context):
    # The same per-layer sliding attention window and rotary age as cached inference.
    n,t = fresh.shape
    time = torch.arange(t,device=fresh.device)
    starts = (time*fresh.long()).cummax(-1).values
    past = torch.maximum(starts,time-context+1)
    token = torch.arange(4*t,device=fresh.device)
    allow = (token//4>=past.repeat_interleave(4,1)[:,:,None]) & (token[None]<=token[:,None])
    return allow[:,None],time-starts


class Model(TeamPolicy):
    def __init__(self,arm):
        if arm not in ARMS+EXTRA+(LARGE,):
            raise ValueError(arm)
        super().__init__()
        self.arm = arm
        self.mode = 'normal'
        cfg = Config(width=WIDTH,heads=8,kv=2,ff=1408,layers=8,context=16,
                     regions=True,motion=True,grid=True)
        self.trunk = Policy(cfg)
        del self.trunk.head,self.trunk.dx,self.trunk.dy,self.trunk.slots,self.trunk.audio
        self.spatial = nn.Identity()
        self.body = nn.Sequential(nn.Linear(192+96+64,256),nn.SiLU(),nn.Linear(256,192),nn.SiLU())
        # Draw the common policy weights before any arm-specific modules.
        self.image = Image('G' if arm==LARGE else arm)
        if arm=='F':
            self.trunk.c = replace(cfg,regions=False)
            del self.trunk.regions
        self.read = Read() if arm in ('D','E','G',LARGE) else None
        if arm in ('G',LARGE):
            # Slice after initialization so all remaining weights start identical to E.
            self.trunk.blocks = self.trunk.blocks[:2]
            self.trunk.c = replace(cfg,layers=2)
        if arm==LARGE:
            # One 1,536-value summary in, the same 128-value interface out.
            self.slow.embedding[1] = nn.Linear(1536,1024)
            self.slow.embedding[2] = nn.LayerNorm(1024)
            self.slow.head[0] = nn.Linear(1024,64)
            self.detail[0] = nn.Linear(1024,64)
            self.planner = TeamMemory(width=1024,layers=15,heads=16)
        for layer in self.trunk.blocks:
            layer.packed_decode = True

    def enable_stereo(self):
        """Attach after loading a visual checkpoint, before building the optimizer."""
        from .policy import stereo_encoder
        if hasattr(self.trunk,'audio'):
            raise RuntimeError('stereo already attached')
        w = self.trunk.decision.weight
        self.trunk.audio = stereo_encoder(w.size(1)).to(w)
        # A visual policy has never trained its audio-present embedding.
        with torch.no_grad():
            w[1].copy_(w[0])
            self.trunk.audio[-1].weight.zero_()
            self.trunk.audio[-1].bias.zero_()

    def features(self,rgb,patches,motion,fresh,cache=None,mode=None,*,sound=None):
        mode = mode or self.mode
        b,t = fresh.shape
        p = patches.flatten(0,1)
        if mode=='swap_dino':
            p = p.roll(len(p)//2,0)
        elif mode=='no_dino':
            p = torch.zeros_like(p)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=p.is_cuda):
            fused,dense,aux = self.image(rgb.flatten(0,1),p,mode)
            if mode=='frame':
                fresh = torch.ones_like(fresh)
            packed = temporal_mask(fresh,16) if cache is None else None
            if mode=='no_flow':
                motion = torch.zeros_like(motion)
            h,tiles = self.trunk.observe(fused.view(b,t,300,384),sound,None if sound is None else ~fresh,
                                         motion=motion,packed=packed,cache=cache,
                                         reset=None if cache is None else fresh[:,0],return_tiles=True)
            if mode=='no_region' and tiles is not None:
                h = h - self.trunk.regions.out(tiles.flatten(2))
            if self.read is None or mode=='no_read':
                direct = h.new_zeros(b,t,96)
            else:
                direct = self.read(h.flatten(0,1),dense,aux).view(b,t,96)
                if mode=='swap_read':
                    direct = direct.roll(b//2,0)
        parts = [h.float(),direct.float()]
        if getattr(self,'keep_regions',False):
            parts.append(tiles.flatten(2).float())
        return torch.cat(parts,-1),aux

    def act(self,feats,z,age):
        if self.mode=='no_plan':
            z,age = torch.zeros_like(z),torch.zeros_like(age)
        return super().act(feats,z,age)

    def forward(self,data,mode=None):
        w,s,t = data['live'].shape
        x,aux = self.features(*(data[k].flatten(0,1) for k in ('rgb','patches','motion','fresh')),mode=mode)
        p,_,z = super().forward(x.view(w,s,t,-1),data['live'],data['fresh'],shuffle=mode=='swap_plan')
        return p,z,aux.view(w,s,t,-1,4)


def spatial_loss(image,out,truth):
    # Focal presence loss plus within-cell displacement and log depth on visible points.
    centers = image.centers
    dist = (truth[:,None,:,:2]-centers[None,:,None]).abs().amax(-1)/image.stride
    nearest,idx = dist.masked_fill(truth[:,None,:,2]<=0,100.).min(-1)
    target = truth.gather(1,idx[...,None].expand(-1,-1,4))
    point = Local.inputs((target[...,:2]-centers)/image.stride,target[...,2:3])
    pos = nearest < .8
    sign = torch.where(pos,-out[...,0],out[...,0])
    cls = F.softplus(sign)*sign.sigmoid().square()
    loc = F.smooth_l1_loss(out[...,1:],point,beta=.1,reduction='none').sum(-1)
    return (cls+2*pos*loc).sum()/pos.sum().clamp_min(16)


def objective(net,data):
    # Every mixed batch starts with one human squad followed by one native squad.
    p,z,aux = net(data)
    ticks = torch.arange(4,device=p.device) < data['ticks'][...,None]
    action = data['action']
    def bc(i):
        return Chunk.action_loss(p[i].split(CHANNELS,-1),action[i,...,:2],action[i].long(),ticks[i])
    human,native = bc(0),bc(1)
    local = spatial_loss(net.image,aux[1].flatten(0,1),data['labels'][1].flatten(0,1))
    # Forecast only human trajectories. No target can cross a demo round boundary.
    z = z[:1]
    xyz,look,goal,valid = targets(data['pose'][:1],z.size(2))
    knots = z[...,128:152].unflatten(-1,(4,6))
    pos = mean(F.smooth_l1_loss(knots[...,:3],xyz,beta=.15,reduction='none').mean(-1),valid[...,:4])
    view = mean(1-(knots[...,3:]*look).sum(-1),valid[...,:4])
    logits,paths = net.candidates(z[...,:128],data['live'][:1,:,::8])
    far,select,_ = team_cost(logits,paths,goal,valid[...,4:])
    plan = .35*(pos+view)+.20*far+.04*select
    loss = human + native + plan + .5*local
    return loss,torch.stack((loss,human,native,plan,local)).detach()
