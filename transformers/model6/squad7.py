"""Model 7. A/C send one latent, B/D send 32. Only C/D learn long map regions."""
import torch
from torch import nn
import torch.nn.functional as F

from .squad66 import STRIDE, boundaries, compress
from .squad69 import LARGE, Model
from .executor import relative
from .squad65 import mean

ARMS = ('A', 'B', 'C', 'D')
HORIZON = 32
SLOTS = 4
KNOTS = (8, 16, 24, 32)
SCALE = (95., 170., 235., 280.)


def select_plan(z, cut, *, skip=None, mode='normal'):
    """Offline selection. Frame 8 still reads plan 0. No skipped update can prolong a life."""
    w, s, t = cut.shape
    frames = torch.arange(t, device=z.device)
    issue = (frames-1).clamp_min(0)//STRIDE
    if skip is not None:
        # Keep the last published plan while the planner still observes the team.
        issue = torch.arange(z.size(2), device=z.device).masked_fill(skip,-1).cummax(0).values[issue]
    age = frames - STRIDE*issue
    life = cut.int().cumsum(2)
    use = ((age>0) & (age<=HORIZON) & (issue>=0)
           & (life == life[:,:,STRIDE*issue.clamp_min(0)]))
    j = offset_index(age, z.size(3), mode)
    valid = use & (mode != 'no_plan')
    return z[:,:,issue.clamp_min(0),j].masked_fill(~valid[...,None],0.), valid


def offset_index(age, length, mode):
    if length==1 or mode=='hold':
        return age*0
    idx = age-1 if isinstance(age,int) else (age-1).clamp(0,HORIZON-1)
    if mode=='reverse':
        idx = idx//STRIDE*STRIDE + STRIDE-1-idx%STRIDE
    return idx


def geometry(pose, groups, fresh=None):
    """Ego coordinates at issue for path/view, at each future frame for local motion."""
    start = torch.arange(groups, device=pose.device)*STRIDE
    frame = start[:,None]+torch.arange(1,HORIZON+1,device=pose.device)
    origin = pose[:,:,start,None]
    after, later = pose[:,:,frame], pose[:,:,frame+4]
    delta = relative(origin,after)
    yaw, pitch = delta[...,3].deg2rad(), -after[...,4].deg2rad()
    look = torch.stack((pitch.cos()*yaw.cos(),pitch.cos()*yaw.sin(),pitch.sin()),-1)
    xyz = delta[...,:3]/position_scale(pose)
    walk = relative(after,later)[...,:2]/50.
    valid = (origin[...,7]>0) & (after[...,7]>0)
    motion_valid = valid & (later[...,7]>0)
    if fresh is not None:
        # Native examples can contain multiple lives in the same clip.
        life = F.pad(fresh.int().cumsum(2),(0,pose.size(2)-fresh.size(2)),value=-1)
        valid = valid & (life[:,:,start,None]==life[:,:,frame])
        motion_valid = motion_valid & (life[:,:,start,None]==life[:,:,frame+4])
    return xyz,look,walk,valid,motion_valid


def position_scale(ref):
    scales = ref.new_tensor([0.,*SCALE])
    i = torch.arange(HORIZON,device=ref.device)
    d = torch.lerp(scales[i//8],scales[i//8+1],(i%8+1)/8)
    return d[:,None]*ref.new_tensor([1.,1.,.32])


class Plan7(nn.Module):
    """New parameters are initialized in the same order in every arm."""
    def __init__(self):
        super().__init__()
        self.query = nn.Parameter(torch.randn(SLOTS,128)*.2)
        self.condition = nn.Linear(512,SLOTS*128)
        self.kv = nn.Linear(128,256)
        self.spatial = nn.Linear(128,1024,bias=False)
        self.slot = nn.Parameter(torch.randn(SLOTS,1024)*.005)
        self.pool = nn.Linear(1024,1,bias=False)
        self.clock = nn.Parameter(torch.randn(HORIZON,128)*.3)
        self.modulate = nn.Linear(1024,128)
        self.delta = nn.Sequential(nn.Linear(128,256),nn.SiLU(),nn.Linear(256,128))
        self.aux = nn.Sequential(nn.Linear(128,192),nn.SiLU(),nn.Linear(192,8))
        self.region = nn.Linear(1024,3*256)
        self.last = nn.Linear(44,32,bias=False)
        self.memory = nn.GRU(448,128,batch_first=True)
        self.residual = nn.Linear(128,128,bias=False)
        # Start from duplicated G200 observations and its unmodified latent.
        for module in (self.spatial,self.pool,self.delta[-1],self.residual):
            nn.init.zeros_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def inputs(self,raw,tiles,summary):
        q = self.query+self.condition(raw[...,:512]).unflatten(-1,(SLOTS,128))
        k,v = self.kv(tiles).chunk(2,-1)
        spatial = (q @ k.transpose(-2,-1)/128**.5).softmax(-1) @ v
        return summary.unsqueeze(-2)+self.slot+self.spatial(spatial)

    def embed(self,actions):
        mouse = actions[...,:2].clamp(-30,30).asinh()
        return self.last(torch.cat((mouse,actions[...,2:]),-1).flatten(-2))


def recurrent(layer,x,cut):
    """One fused GRU per batch. Split at spawns, including mid-clip native respawns."""
    n,t,d = x.shape
    # Group lengths never exceed t. No future inputs affect an earlier hidden state.
    row,first = torch.where(cut)
    offsets = torch.arange(t,device=x.device)
    frame = (first[:,None]+offsets).clamp_max(t-1)
    out = layer(x[row[:,None],frame])[0]
    group = cut.flatten().long().cumsum(0).view(n,t)-1
    return out[group,offsets-first[group]]


class Model7(Model):
    keep_regions = True
    compact = False
    static = False
    guided = False
    limited = False

    def __init__(self,arm,weights):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(LARGE)
        self.load_state_dict(weights,strict=True)
        self.arm = arm
        self.dense = arm in ('B','D')
        self.long = arm in ('C','D')
        self.v7 = Plan7()
        # Fold the 64+64 latent adapter into a 416-wide first layer. Remove the
        # age column and the route/waypoint inputs. No frozen G200 actor or KL.
        old = self.body[0]
        self.body[0] = nn.Linear(416,256)
        with torch.no_grad():
            self.body[0].weight[:,:352].copy_(old.weight)
            self.body[0].weight[:,352:].copy_(old.weight[:,288:] @ self.adapter.weight[:,:64])
            self.body[0].bias.copy_(old.bias)
        del self.near,self.guide,self.routes,self.choose,self.adapter
        self.stream = Live7
        self.slots = SLOTS

    def static_executor(self, *, guided=False, limited=False):
        """Static is a model property, independent of plan interventions."""
        self.static = True
        self.guided,self.limited = guided,limited
        if guided:
            # The only extra input is the predicted local 250 ms displacement.
            # Stop gradients at that interface so BC cannot use it to encode keys.
            self.v7.walk = nn.Sequential(nn.Linear(2,32),nn.SiLU(),nn.Linear(32,6))
            nn.init.zeros_(self.v7.walk[-1].weight)
            nn.init.zeros_(self.v7.walk[-1].bias)

    @property
    def intent_width(self):
        return 131 if self.guided else 128

    def simplify(self):
        """One G200 observation, no GRU, no history of actions. Keep temporal vision."""
        self.compact = True
        self.slots = 1
        self.keep_regions = False
        for key in ('slot','query','spatial','condition','kv','pool','last','memory','residual','region'):
            delattr(self.v7,key)

    def plans(self,raw,regions,live,reset,cache=None,offset=0,comm=True):
        # [world,player,issue,slot,channel] -> [world,player*slot,issue,channel]
        w,s,g = live.shape
        summary = self.slow.embedding(raw)
        x = summary.unsqueeze(-2) if self.compact else self.v7.inputs(raw,regions,summary)
        if self.mode=='no_spatial':
            x = summary.unsqueeze(-2).expand_as(x)
        if self.slots==1:
            x = x.mean(-2,keepdim=True)
        def seats(m):
            return m.repeat_interleave(self.slots,1)
        y = self.planner(x.transpose(2,3).flatten(1,2),seats(live),seats(reset),
                         comm,cache,offset,slots=self.slots)
        y = y.unflatten(1,(s,self.slots)).transpose(2,3)
        context = y.squeeze(-2) if self.compact else (self.v7.pool(y).softmax(-2)*y).sum(-2)
        base = self.project(context).unsqueeze(-2)
        q = base + (1+self.v7.modulate(context).unsqueeze(-2).tanh())*self.v7.clock
        states = base+self.v7.delta(q)
        sent = states if self.dense else base
        if self.guided:
            # A zero predicted velocity is a valid goal. The last column
            # distinguishes it from a missing plan after a spawn.
            walk = self.forecast7(states.detach())[2].detach()
            sent = torch.cat((sent,walk,torch.ones_like(walk[...,:1])),-1)
        return sent.masked_fill(~live[...,None,None],0.), states, context

    def forecast7(self,states):
        # The same time-conditioned readout supervises both interfaces.
        a = self.v7.aux(states + self.v7.clock)
        return a[...,:3], F.normalize(a[...,3:6],dim=-1,eps=1e-4), a[...,6:]

    def losses(self,states,context,pose,fresh=None):
        xyz,look,walk,valid,ok = geometry(pose,states.size(2),fresh)
        pred,view,motion = self.forecast7(states)
        def cost(a,b,mask):
            return mean(F.smooth_l1_loss(a,b,beta=.15,reduction='none').mean(-1),mask)
        short = (cost(pred,xyz,valid) + mean(1-(look*view).sum(-1),valid)
                 + .5*cost(motion,walk,ok))
        region = short.new_zeros(())
        if self.long:
            start = torch.arange(states.size(2),device=states.device)*STRIDE
            after = pose[:,:,start[:,None]+start.new_tensor([80,160,240])]
            xy = ((after[...,:2]/512).floor().long()+8).clamp(0,15)
            labels = xy[...,0]*16+xy[...,1]
            logits = self.v7.region(context).unflatten(-1,(3,256))
            ce = F.cross_entropy(logits.flatten(0,-2),labels.flatten(),reduction='none')
            region = mean(ce.view_as(labels),(pose[:,:,start,None,7]>0)&(after[...,7]>0))
        return short,region

    def visual7(self,features):
        return torch.cat((self.visual(features[...,:512].float()),features[...,512:608].float()),-1)

    def emit(self,visual,intent,memory):
        # Residual recurrence keeps the transferred latent path usable from step zero.
        state = intent[...,:128]
        if not (self.static or self.compact or self.mode=='no_gru'):
            state = state+self.v7.residual(memory)
        h = self.body(torch.cat((visual,state),-1))
        p = self.action(h).unflatten(-1,(4,15))
        if self.guided:
            prior = self.v7.walk(intent[...,128:130]).unsqueeze(-2)
            valid = intent[...,130:131].unsqueeze(-2)
            move = p[...,2:8]
            if self.limited:
                # Bound *differences* within each 3-way movement axis. Preserve
                # the original controller in frames with no plan.
                axes = move.unflatten(-1,(2,3))
                centered = axes-axes.mean(-1,keepdim=True)
                move = torch.where(valid.bool(),centered.tanh().flatten(-2),move)
            if self.mode!='no_goal':
                move = move+valid*prior
            p = torch.cat((p[...,:2],move,p[...,8:]),-1)
        if self.mode=='cool':
            # Evaluation only. Equivalent to changing movement temperature
            # from .7 to .35, with identical mouse, buttons and sampling RNG.
            p = torch.cat((p[...,:2],2*p[...,2:8],p[...,8:]),-1)
        return p,self.value(h)

    def sequence(self,f,live,fresh,action,valid,*,skip=None,continuous=False):
        w,s,t = live.shape
        cut = boundaries(live,fresh)
        obs = F.pad(f[:,:,:1-STRIDE,:512],(0,0,STRIDE-1,0))
        c = F.pad(cut[:,:,:1-STRIDE],(STRIDE-1,0),value=True)
        c = c.unflatten(2,(-1,STRIDE))
        raw = compress(obs.unflatten(2,(-1,STRIDE)),c)
        tiles = None if self.compact else f[:,:,::STRIDE,608:].unflatten(-1,(12,128))
        z,states,ctx = self.plans(raw,tiles,live[:,:,::STRIDE],c.any(-1))
        intent,_ = select_plan(z,cut,skip=skip,mode=self.mode)
        if self.static or self.compact:
            if self.training and self.static:
                # Match the historical B_static dropout RNG stream so the next
                # native batch sees exactly the same withheld planner refreshes.
                torch.rand((w,s,t,1),device=f.device)
            p,v = self.emit(self.visual7(f),intent,None)
            return p,v,states,ctx
        prev = self.v7.embed(action).masked_fill(~valid[...,None],0.)
        prev = F.pad(prev[:,:,:-1],(0,0,1,0)).masked_fill(cut[...,None],0.)
        if self.training:
            # Drop whole previous commands to limit copying under teacher forcing.
            prev = prev.masked_fill(torch.rand_like(prev[...,:1])<.5,0.)
        if self.mode=='no_prev':
            prev = torch.zeros_like(prev)
        visual = self.visual7(f)
        x = torch.cat((visual,intent,prev),-1).flatten(0,1)
        if continuous:  # index guarantees no respawn. Dead tails never contribute a loss.
            mem = self.v7.memory(x)[0]
        else:
            mem = recurrent(self.v7.memory,x,(cut & live | (torch.arange(t,device=f.device)==0)).flatten(0,1))
        p,v = self.emit(visual,intent,mem.unflatten(0,(w,s)))
        return p,v,states,ctx

    def forward(self,data,**kwargs):
        w,s,t = data['live'].shape
        rgb,p,m,r = (data[k].flatten(0,1) for k in ('rgb','patches','motion','fresh'))
        f,aux = self.features(rgb,p,m,r)
        out = self.sequence(f.view(w,s,t,-1),data['live'],data['fresh'],data['action'],
                            data['ticks']>0,**kwargs)
        return (*out,aux.view(w,s,t,-1,4))

class Live7:
    """One cache per world. One memory per player, kept across planner updates."""
    def __init__(self,net,worlds,comm=True):
        self.net,self.w,self.comm = net,worlds,comm
        self.cache = net.planner.cache(worlds,slots=net.slots,
                                       groups=getattr(net,'max_groups',312))
        self.t = 0
        self.age = 0
        self.z = None
        self.history,self.cuts = [],[]

    def observe_action(self,commands):
        if not (self.net.compact or self.net.static):
            self.prev = self.net.v7.embed(commands)

    def __call__(self,f,alive,fresh):
        net,w,n = self.net,self.w,len(f)
        if self.t==0:
            self.ready = self.last = torch.zeros_like(alive)
            self.prev = f.new_zeros(n,32)
            self.memory = f.new_zeros(1,n,128)
            self.history = [f.new_zeros(n,512)]*(STRIDE-1)
            self.cuts = [torch.ones_like(alive)]*(STRIDE-1)
        cut = ~alive | ~self.last | fresh
        self.last = alive.clone()
        self.ready = self.ready & ~cut
        self.prev = self.prev.masked_fill(cut[:,None],0.)
        self.memory = self.memory.masked_fill(cut[None,:,None],0.)
        if net.mode=='no_prev':
            self.prev.zero_()
        if net.mode=='reset' and self.age==1:
            self.memory.zero_()
        intent = f.new_zeros(n,net.intent_width)
        if self.z is not None and self.age<=HORIZON and net.mode!='no_plan':
            idx = offset_index(self.age,self.z.size(1),net.mode)
            intent = self.z[:,idx]*self.ready[:,None]
        visual = net.visual7(f)
        x = torch.cat((visual,intent,self.prev),-1)
        if not (net.static or net.compact or net.mode=='no_gru'):
            _,self.memory = net.v7.memory(x[:,None],self.memory)
        out = net.emit(visual,intent,self.memory[0])
        self.history.append(f[:,:512].float())
        self.cuts.append(cut)
        if self.t%STRIDE==0:
            g = self.t//STRIDE
            cuts = torch.stack(self.cuts,1)
            raw = compress(torch.stack(self.history,1),cuts).view(w,5,1,-1)
            tiles = None if net.compact else f[:,608:].float().reshape(w,5,1,12,128)
            z,states,_ = net.plans(raw,tiles,alive.view(w,5,1),cuts.any(1).view(w,5,1),
                                   self.cache,g,self.comm)
            if hasattr(net,'experiment'):
                z = net.experiment.issue(z,states,alive.view(w,5),g)
            if net.mode!='slow_refresh' or g%4==0:
                self.z = z.reshape(n,-1,net.intent_width)
                self.ready = alive.clone()
                self.age = 0
            self.history.clear()
            self.cuts.clear()
        self.t += 1
        self.age += 1
        return out
