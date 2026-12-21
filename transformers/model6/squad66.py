"""One causal team transformer. Eight frames per token, five simultaneous queries."""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
import torch.nn.functional as F

from .policy import Block, Config
from .squad65 import Squad, mean

ARMS = ('individual', 'joint', 'forecast', 'lighter')
STRIDE = 8
MAX_GROUPS = 312  # 156 seconds covers the longest team simulator episode.


def boundaries(live, fresh):
    # Derive the same reset at spawn in demonstrations and during replay.
    return ~live | fresh | ~F.pad(live[:,:,:-1], (1,0))


def compress(h, cut):
    """Last two features and trailing eight-frame mean. Stop at each life boundary."""
    # [..., frames=8, width], cut[j] excludes frames strictly earlier than j.
    ok = F.pad(cut[...,1:].flip(-1).int().cumsum(-1).flip(-1)==0,(0,1),value=True)
    valid = ok.float()
    avg = (h * valid[...,None]).sum(-2) / valid.sum(-1,keepdim=True)
    return torch.cat((h[...,-1,:], h[...,-2,:]*valid[...,-2,None], avg),-1)


class TeamMemory(nn.Module):
    """Half the heads track a player across time. Half can see the entire squad."""
    def __init__(self, *, width=256, layers=4, heads=4):
        super().__init__()
        if heads%2 or width%(2*heads):
            raise ValueError('need pairs of personal/team heads and even rotary dimensions')
        c = self.config = Config(width=width,heads=heads,kv=heads,layers=layers,ff=3*width)
        self.status = nn.Embedding(3,c.width)  # unavailable, continuing, new life
        self.layers = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.norm = nn.LayerNorm(c.width)
        self.register_buffer('freq',10000**(-torch.arange(0,c.dim,2).float()/c.dim))

    def cache(self, worlds, *, slots=1, groups=None, dtype=None):
        c = self.config
        if groups is None:
            groups = MAX_GROUPS
        return self.freq.new_empty((c.layers,2,worlds,c.kv,groups*5*slots,c.dim),dtype=dtype)

    def forward(self,x,alive,reset,joint,cache=None,offset=0,*,timestamps=None,all_heads=False,slots=1):
        w,s,count,d = x.shape
        status = alive.long()*(1+reset.long())
        x = x.masked_fill(~alive[...,None],0.) + self.status(status)
        x = x.transpose(1,2).reshape(w,count*s,d)
        # Shared rotary timestamp within each group. Seat labels have no ordering.
        end = (offset+count)*s
        keys = torch.arange(end,device=x.device)
        queries = keys[offset*s:]
        time = queries//s
        causal = time[:,None] >= keys[None,:]//s
        # Consecutive spatial slots belong to one seat and share its personal history.
        personal = causal & ((queries[:,None]%s//slots)==(keys[None,:]%s//slots))
        if slots>1 and joint and cache is None:
            # At 2,400 tokens, materializing 16 dense masks inside every SDPA
            # backward exceeds 32 GB. Broadcast one per half of the heads.
            mask = (personal,causal)
        else:
            mask = (torch.stack([personal]*(self.config.heads//2)+[causal]*(self.config.heads//2))[None]
                    if joint else personal)
        if all_heads:
            mask = causal
        position = time if timestamps is None else timestamps[time]
        angle = position[None,None,:,None]*self.freq
        cos,sin = angle.cos(),angle.sin()
        write = None if cache is None else queries.expand(w,-1)
        if hasattr(self, 'branches'):
            x = x.unsqueeze(-2).expand(-1,-1,self.branches,-1)
        for i,layer in enumerate(self.layers):
            history = None if cache is None else cache[i,:,:,:,:end,:]
            if d>=1024 and torch.is_grad_enabled() and w*count>120 and cache is None:
                x = checkpoint(layer,x,cos,sin,mask,use_reentrant=False,preserve_rng_state=False)
            else:
                x = layer(x,cos,sin,mask,history,write)
        if hasattr(self, 'branches'):
            x = x.mean(-2)
        return self.norm(x).reshape(w,count,s,d).transpose(1,2)


class Live66:
    """Append one synchronized group every eight frames. Read it one decision later."""
    def __init__(self,net,worlds,comm=True):
        self.net,self.w,self.comm = net,worlds,comm
        self.cache = net.planner.cache(worlds)
        self.history,self.cuts = [],[]
        self.t = 0

    def __call__(self,features,alive,fresh):
        phase = self.t%STRIDE
        h = features[:,:512].float()
        if self.t==0:
            self.z = h.new_zeros(len(h),getattr(self.net,'plan_width',128))
            self.last = self.ready = torch.zeros_like(alive)
            self.history = [torch.zeros_like(h)]*(STRIDE-1)
            self.cuts = [torch.ones_like(alive)]*(STRIDE-1)
        cut = ~alive | ~self.last | fresh
        self.last = alive.clone()
        self.ready = self.ready & ~cut
        use = self.ready.float()[:,None]
        p,v = self.net.act(features,self.z*use,use*((phase or STRIDE)/STRIDE))
        self.history.append(h)
        self.cuts.append(cut)
        if phase==0:
            offset = self.t//STRIDE
            if offset>=MAX_GROUPS:
                raise ValueError('begin a new stream at each round')
            cuts = torch.stack(self.cuts,1)
            raw = compress(torch.stack(self.history,1),cuts).view(self.w,5,1,-1)
            self.z = self.net.plan_group(raw,alive.view(self.w,5,1),cuts.any(1).view(self.w,5,1),
                                         self.comm,self.cache,offset).reshape_as(self.z)
            self.ready = alive.clone()
            self.history.clear()
            self.cuts.clear()
        self.t += 1
        return p,v


class Joint(Squad):
    stream = Live66
    cadence = STRIDE
    rates = dict(planner=.0003,peer=.001)

    def __init__(self,arm,base=None):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__('solo_rich',base)
        self.arm,self.connected = arm,arm!='individual'
        del self.exchange,self.merge,self.slow.memory
        self.planner = TeamMemory()
        if arm in ('forecast','lighter'):
            self.peer = nn.Linear(128,16*16)

    def peer_loss(self,z,pose):
        """For each live player predict the distribution of other players' cells in 2 s."""
        if not hasattr(self,'peer'):
            return z.new_zeros(())
        start = torch.arange(z.size(2),device=z.device)*STRIDE
        live = pose[:,:,start,7]>0
        future = pose[:,:,start+32]
        xy = ((future[...,:2]/384).floor().long()+8).clamp(0,15)
        labels = F.one_hot(xy[...,0]*16+xy[...,1],256).float()
        labels *= (live & (future[...,7]>0))[...,None]
        peers = labels.sum(1,keepdim=True)-labels
        count = peers.sum(-1)
        cost = -(self.peer(z).log_softmax(-1)*peers).sum(-1)/count.clamp_min(1)
        return .25*mean(cost,live & (count>0))

    def plan_group(self,raw,alive,reset,comm,cache=None,offset=0):
        x = self.slow.embedding(raw)
        y = self.planner(x,alive,reset,self.connected and comm,cache,offset)
        return self.project(y).masked_fill(~alive[...,None],0.)

    def forward(self,feats,live,fresh=None,*,comm=True,shuffle=False):
        w,s,t,_ = feats.shape
        if t%STRIDE or t>MAX_GROUPS*STRIDE:
            raise ValueError('need complete half-second blocks within one episode')
        cut = boundaries(live,torch.zeros_like(live) if fresh is None else fresh)
        # At time 0 only the first frame is available. The next group covers 1..8.
        h = F.pad(feats[:,:,:1-STRIDE,:512].float(),(0,0,STRIDE-1,0))
        c = F.pad(cut[:,:,:1-STRIDE],(STRIDE-1,0),value=True).unflatten(2,(-1,STRIDE))
        raw = compress(h.unflatten(2,(-1,STRIDE)),c)
        z = self.plan_group(raw,live[:,:,::STRIDE],c.any(-1),comm)
        plan = z.roll(1,0) if shuffle else z
        # A plan computed at t can act on [t+1, t+8], unless interrupted.
        new = F.pad(cut[:,:,1:],(0,1)).unflatten(2,(-1,STRIDE))
        valid = (new.int().cumsum(-1)==0).flatten(2)
        use = F.pad(valid[:,:,:-1],(1,0)) & live
        plan = F.pad(plan.repeat_interleave(STRIDE,2)[:,:,:-1],(0,0,1,0))
        age = ((torch.arange(t,device=z.device)-1)%STRIDE+1)/STRIDE
        params,value = self.act(feats,plan*use[...,None],(age*use)[...,None])
        return params,value,z
