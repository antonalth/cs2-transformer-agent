"""Model 6.5. One message per active teammate, one executor and two training readouts."""
import torch
from torch import nn
import torch.nn.functional as F

from .single import Single, CHANNELS, split_lives
from .executor import relative
from .slow import encode
from .teacher import Chunk

ARMS = ('solo_base','solo_rich','team_base','team_rich')
HZ = 16
REGIONS = 16*16


class Squad(Single):
    def __init__(self, arm, base=None):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__('human')
        if base is not None:
            self.load_state_dict(base)
        self.arm = arm
        self.connected = arm.startswith('team')
        self.rich = arm.endswith('rich')
        self.exchange = nn.Linear(256,3*64)
        self.merge = nn.Linear(64,256,bias=False)
        self.detail = nn.Sequential(nn.Linear(256,64),nn.LayerNorm(64))
        self.adapter = nn.Linear(65,64,bias=False)
        # Keep the pretrained path available at initialization.
        nn.init.zeros_(self.adapter.weight)
        nn.init.normal_(self.merge.weight,std=.003)
        self.forecast = nn.Linear(128,48+4*REGIONS if self.rich else 20)
        self.value = nn.Linear(192,2)
        nn.init.zeros_(self.value.weight)
        nn.init.zeros_(self.value.bias)

    def inputs(self, token, alive, reset, comm=True):
        # Shape [world, seat, refresh, ...]. Avoid using a prior life's visual history.
        x = torch.cat((token[...,:512],token[...,512:].masked_fill(reset[...,None],0)),-1)
        x = self.slow.embedding(x)
        if self.connected and comm:
            q,k,v = self.exchange(x.transpose(1,2)).chunk(3,-1)
            mask = alive.transpose(1,2).unsqueeze(-2)
            others = mask & ~torch.eye(5,dtype=torch.bool,device=x.device)
            scores = (q @ k.transpose(-2,-1))/8
            weights = scores.masked_fill(~others,-1e4).softmax(-1)*others
            x = x + self.merge(weights@v).transpose(1,2)
        return x.masked_fill(~alive[...,None],0)

    def project(self, y):
        return torch.cat((self.slow.head(y),self.detail(y)),-1)

    def act(self, feats, z, age):
        cond = z[...,:64] + self.adapter(torch.cat((z[...,64:],age),-1))
        x = self.body(torch.cat((self.visual(feats[...,:512].float()),
                                 self.spatial(feats[...,512:].float()),cond),-1))
        return self.action(x).unflatten(-1,(4,15)),self.value(x)

    def forward(self, feats, live, fresh=None, *, comm=True, shuffle=False):
        w,s,t,_ = feats.shape
        h = feats[...,:512].float().unflatten(2,(-1,HZ))
        prev = F.pad(h[:,:,:-1],(0,0,0,0,1,0))
        token = torch.cat((h[:,:,:,0],prev[:,:,:,-1],prev.mean(-2)),-1)
        seats = live[:,:,::HZ]
        if fresh is None:
            reset = torch.zeros_like(seats)
            use = live.clone()
            use[:,:,0] = False
        else:
            f = fresh.unflatten(2,(-1,HZ))
            reset = f[...,0] | F.pad(f[:,:,:-1,1:].any(-1),(1,0))
            # The next plan arrives one decision after observation, including at spawn.
            use = live & ~(F.pad(fresh[:,:,1:],(0,1)).unflatten(2,(-1,HZ)).int().cumsum(-1)>0).flatten(2).roll(1,2)
            use[:,:,0] = False
        x = self.inputs(token,seats,reset,comm).flatten(0,1)
        if fresh is None:
            y = self.slow.memory(x)[0]
        else:
            life,age,shape = split_lives(reset.flatten(0,1))
            seq = x.new_zeros(*shape,x.size(-1))
            seq[life,age] = x.flatten(0,1)
            y = self.slow.memory(seq)[0][life,age].view_as(x)
        z = self.project(y.unflatten(0,(w,s))).masked_fill(~seats[...,None],0.)
        message = z.roll(1,0) if shuffle else z
        message = F.pad(message.repeat_interleave(HZ,2)[:,:,:-1],(0,0,1,0))
        age = ((torch.arange(t,device=z.device)-1)%HZ+1)/HZ
        params,value = self.act(feats,message*use[...,None],(age*use)[...,None])
        return params,value,z


class LivePlan:
    """One-decision planning delay. Flush a respawned seat without resetting its peers."""
    def __init__(self, net, worlds, comm=True):
        self.net,self.w,self.comm = net,worlds,comm
        self.history = []
        self.memory = self.pending = self.z = self.available = None
        self.t = 0

    def __call__(self, features, alive, fresh):
        age = self.t % HZ
        if self.pending is None:
            self.pending = torch.ones_like(fresh)
            self.available = torch.zeros_like(fresh)
            self.z = features.new_zeros(len(features),128,dtype=torch.float32)
        self.pending |= fresh
        self.available &= alive & ~fresh
        active = self.available.float()[:,None]
        params,val = self.net.act(features,self.z*active,active*((age or HZ)/HZ))
        h = features[:,:512].float()
        if not age:
            last = self.history[-1] if self.history else torch.zeros_like(h)
            avg = torch.stack(self.history).mean(0) if self.history else last
            token = torch.cat((h,last,avg),-1).view(self.w,5,1,-1)
            x = self.net.inputs(token,alive.view(self.w,5,1),self.pending.view(self.w,5,1),self.comm)
            if self.memory is not None:
                self.memory = self.memory.masked_fill(self.pending[None,:,None],0.)
            y,self.memory = self.net.slow.memory(x.flatten(0,1),self.memory)
            self.z = self.net.project(y[:,0])
            self.pending.zero_()
            self.available.copy_(alive)
            self.history.clear()
        self.history.append(h)
        self.t += 1
        return params,val


def mean(cost, valid):
    return (cost*valid).sum()/valid.sum().clamp_min(1)


def labels(pose, n, stride=HZ):
    """Use only the current heading as the reference for all near targets."""
    start = torch.arange(n,device=pose.device)*stride
    when = start[:,None]+start.new_tensor([4,8,12,16,20,24,28,32,80,160,320,480])
    future = pose[:,:,when]
    origin = pose[:,:,start,None]
    valid = (future[...,7]>0) & (origin[...,7]>0)
    rel = relative(origin,future)
    yaw = rel[...,:8,3].deg2rad()
    pitch = -future[...,:8,4].deg2rad()
    direction = torch.stack((pitch.cos()*yaw.cos(),pitch.cos()*yaw.sin(),pitch.sin()),-1)
    xy = ((future[...,8:,:2]/384).floor().long()+8).clamp(0,15)
    return rel,direction,xy[...,0]*16+xy[...,1],valid


def forecast_loss(net,z,pose):
    rel,direction,area,valid = labels(pose,z.size(2),getattr(net,'cadence',HZ))
    pred = net.forecast(z)
    if net.rich:
        near = pred[...,:48].unflatten(-1,(8,6))
        scale = pose.new_tensor([50,95,135,170,205,235,260,280])[:,None]*pose.new_tensor([1.,1.,.32])
        pos = F.smooth_l1_loss(near[...,:3],rel[...,:8,:3]/scale,reduction='none',beta=.15)
        gaze = 1-(F.normalize(near[...,3:],dim=-1)*direction).sum(-1)
        loc = F.cross_entropy(pred[...,48:].reshape(-1,REGIONS),area.flatten(),reduction='none')
        return (mean(pos.mean(-1)+gaze,valid[...,:8])
                +.12*mean(loc.view_as(area),valid[...,8:]))
    near = rel[...,1:8:2,:]
    ref = encode(torch.cat((near[...,:3].flatten(-2),near[...,0,3:]),-1))
    v = valid[...,1:8:2]
    near_mask = torch.cat((v.repeat_interleave(3,-1),v[...,:1].expand(*v.shape[:-1],2)),-1)
    delta = F.smooth_l1_loss(pred[...,:14],ref,beta=.15,reduction='none')
    goals = rel[...,8:11,:2]/pose.new_tensor([450.,700.,1050.])[:,None]
    far = F.smooth_l1_loss(pred[...,14:].unflatten(-1,(3,2)),goals,beta=.2,reduction='none')
    return mean(delta,near_mask)+mean(far.mean(-1),valid[...,8:11])


def supervised(net,batch,*,return_params=False,**kwargs):
    feats,pose,action,valid = batch
    live = pose[:,:,:feats.size(2),7]>0
    params,_,z = net(feats,live,**kwargs)
    ticks = valid[...,None].expand_as(action[...,0])
    bc = Chunk.action_loss(params.split(CHANNELS,-1),action[...,:2],action.long(),ticks)
    aux = forecast_loss(net,z,pose)
    if hasattr(net,'peer_loss'):
        aux = aux + net.peer_loss(z,pose)
    axes = torch.stack([x[...,0,:].argmax(-1) for x in params.split(CHANNELS,-1)[1:3]],-1)
    ref = action[...,0,2:4]
    acc = mean((axes==ref).all(-1).float(),valid & (ref<3).all(-1))
    return (bc,aux,acc,params) if return_params else (bc,aux,acc)
