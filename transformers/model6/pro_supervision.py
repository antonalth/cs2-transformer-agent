"""Model 7 supervised policy. Only human demonstrations teach actions and plans."""
import ctypes as ct
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from . import quick_team as qt
from .dm_local import Local
from .squad69_long import imitation
from .squad69_optim import groups
from .team_study_net import Study

BUILD = Path('/work/build-perception')
RECIPE = dict(version='pro-v1',action='human',contact_extra=.5,trajectory=.35,
              perception=.5,sim_fraction=.5,ally_fraction=.5,minimum_pixels=4,
              optimizer_groups='pro-v1',sim='vision-only',stereo='steam-balanced')


class Labels:
    replay = BUILD/'viewmodel/libm6render.so'
    team = BUILD/'team/libeval.so'
    sim = BUILD/'team/libeval_sim.so'

    def __init__(self,audit=False):
        self.audit = audit

    @torch.no_grad()
    def verify(self,r,hits,truth,s,items):
        # Pilot only. Every positive must correspond to an actual covered body
        # pixel and a live, non-self actor on the specified side.
        n = len(s)
        ids = s[:,107:108].long()
        players = s[:,:90].view(n,10,9)
        who = torch.arange(10,device=s.device)[None]
        enemy = players[...,6] != players[...,6].gather(1,ids)
        vis = truth[...,2]>0
        pix = (truth[...,1].long()*320+truth[...,0].long())
        observed = hits.flatten(1).gather(1,pix)&15
        bad = ((who==ids)|(players[...,7]<=0)|(enemy!=(truth[...,3]>0))|(observed!=who+1))
        if (vis&bad).any():
            raise RuntimeError('pixel labels disagree with rendered seat or side')
        if not getattr(r,'checked_empty',False):
            empty = s.clone()
            empty[:,:90].view(n,10,9)[...,7] = 0
            empty[torch.arange(n,device=s.device),ids[:,0]*9+7] = 1
            r(empty,sequence=n,items=items)
            if hits.any():
                raise RuntimeError('empty scene produced labels')
            r.checked_empty=True

    def bind(self,r,name):
        assert (r.width,r.height,r.backend)==(320,240,2)
        pixels = torch.empty(len(r.env),240,320,device=r.device,dtype=torch.int32)
        setattr(self,name,pixels)
        p,i = ct.c_void_p,ct.c_int
        r.lib.m7_bind_targets.argtypes=[p,i,p]
        r.lib.m7_collect_targets.argtypes=[p,p,p,p,p,i,p]
        if r.lib.m7_bind_targets(pixels.data_ptr(),len(pixels),r.stream.cuda_stream):
            raise RuntimeError('pixel labels binding failed')

    def collect(self,r,hits):
        n = len(hits)
        assert hits.is_contiguous() and hits.shape==(n,240,320) and n<=len(r.env)
        counts = hits.new_zeros(n,10)
        best = hits.new_full((n,10),2**31-1)
        out = hits.new_empty((n,10,4),dtype=torch.float32)
        if r.lib.m7_collect_targets(hits.data_ptr(),counts.data_ptr(),best.data_ptr(),
                                   r.env.data_ptr(),out.data_ptr(),n,r.stream.cuda_stream):
            raise RuntimeError('pixel label readback failed')
        return out

    @torch.no_grad()
    def images(self,on,batch):
        # The only native inputs are state bytes and reset flags. The output
        # never enters the planner, action head, audio encoder or temporal cache.
        states,ends = (x.cuda(non_blocking=True) for x in batch)
        env = on.native
        env.worlds.copy_(states)
        env.project()
        rows = env.scan()
        env.check(env.lib.m63_view(env.renderer.handle,env.renderer.env.data_ptr(),
                                  env.rgb.data_ptr(),env.n,env.stream.cuda_stream))
        rgb = env.display(env.rgb,live=True,hits=self.native)
        on.dust(rgb,rows[:,:10].repeat_interleave(5,0),env.ids().flatten(),self.native)
        truth = self.collect(env.renderer,self.native)
        def pack(x):
            return x.unflatten(0,(-1,5)).transpose(0,1).flatten(0,1).contiguous()
        fresh = ends.T.roll(1,1)
        fresh[:,0] = True
        cut = fresh.flatten()
        rgb = pack(rgb)
        patches,motion = on.front.features(rgb,cut)
        return (rgb,patches,motion,cut),pack(truth)


def attach(net):
    assert isinstance(net,Study) and net.arm=='null_xy_deep'
    # Enemy logits continue into the existing XY path. Ally logits are auxiliary
    # only and omitted from inference snapshots. Low priors for very sparse labels.
    net.ally = nn.Linear(96,4,device=net.detect.weight.device)
    with torch.no_grad():
        for layer in (net.detect,net.ally):
            layer.bias[0] = -4.
    assignments = {id(p):g for g in groups(net) for p in g['params']}
    for name in ('detect.weight','ally.weight','v7.aux.2.weight','body.4.weight'):
        assert not assignments[id(net.get_parameter(name))]['muon']
    assert assignments[id(net.query.weight)]['muon']
    for layer in (net.vkv,net.akv):
        assert assignments[id(layer.weight)]['split']==(96,96)


def points(image,truth,enemy):
    # At most four 8px grid sites per observed body. Compact nearest-point
    # reduction avoids a [frames,1200,10,2] distance tensor on long clips.
    n,m,_ = truth.shape
    xy = truth[...,:2]
    base = (xy/image.stride-.5).floor().long()
    off = torch.tensor([[0,0],[1,0],[0,1],[1,1]],device=xy.device)
    cells = base[:,:,None]+off
    site = (cells[...,1].clamp(0,29)*40 + cells[...,0].clamp(0,39))
    dist = (image.centers[site]-xy[:,:,None]).abs().amax(-1)/image.stride
    valid = (truth[...,2]>0)&(truth[...,3]==int(enemy))
    score = (dist*65536).long()*m+torch.arange(m,device=xy.device)[None,:,None]
    invalid = 2**31-1
    score = score.masked_fill(~valid[:,:,None]|(dist>=.8),invalid)
    nearest = score.new_full((n,1200),invalid)
    nearest.scatter_reduce_(1,site.flatten(1),score.flatten(1),'amin')
    pos = nearest!=invalid
    target = truth.gather(1,(nearest%m)[...,None].expand(-1,-1,4))
    point = Local.inputs((target[...,:2]-image.centers)/image.stride,target[...,2:3])
    return pos,point


def spatial(image,out,truth,enemy):
    pos,point = points(image,truth,enemy)
    sign = torch.where(pos,-out[...,0],out[...,0])
    cls = F.softplus(sign)*sign.sigmoid().square()
    loc = F.smooth_l1_loss(out[...,1:],point,beta=.1,reduction='none').sum(-1)
    # A quiet clip still teaches negatives. Limit its multiplier when devoid of contacts.
    return (cls+2*pos*loc).sum()/pos.sum().clamp_min(max(16,len(out)//8))


def action_loss(p,action,valid,idx,truth):
    seen = (truth[...,3]>0).any(-1)
    contact = valid.new_zeros(valid.numel()).index_copy_(0,idx,seen).view_as(valid)&valid
    ticks = valid[...,None].expand_as(action[...,0])
    total = imitation(p,action,ticks)[0]
    # Give a visible encounter 50% extra action weight. No resampling or truncation.
    share = RECIPE['contact_extra']*contact.sum()/valid.sum().clamp_min(1)
    focus = imitation(p,action,contact[...,None].expand_as(ticks))[0]
    return (total+share*focus)/(1+share)


class ProObjective(nn.Module):
    def __init__(self,net):
        super().__init__()
        self.net = net

    def forward(self,human,native,bot_pose,scale):
        from .team_study_full import sensory,recompute
        assert bot_pose is None
        net = self.net
        inputs,valid,action,pose,htruth = human
        native_images,ntruth = native
        rgb,patch,motion,cut = native_images
        flow = qt.flow(rgb,cut)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            p,z,hgrid = sensory(net,inputs,with_ally=True)
            v = recompute(net.visual_map,rgb,patch,motion,flow).reshape(len(rgb),1200,96)
            ngrid = torch.cat((net.detect(v),net.ally(v)),-1).float()
        act = action_loss(p.float(),action,valid,inputs[4],htruth)
        plan = net.losses(z.float(),None,pose[None])[0]
        def perception(grid,truth):
            foe = spatial(net.image,grid[...,:4],truth,True)
            friend = spatial(net.image,grid[...,4:],truth,False)
            return foe,friend
        he,ha = perception(hgrid,htruth)
        ne,na = perception(ngrid,ntruth)
        f = RECIPE['ally_fraction']
        s = RECIPE['sim_fraction']
        loss = scale*(act+RECIPE['trajectory']*plan)+RECIPE['perception']*(
            (1-s)*scale*((1-f)*he+f*ha)+s*((1-f)*ne+f*na))
        metrics = [loss,scale*act,scale*plan,scale*he,scale*ha,ne,na]
        return loss,torch.stack(metrics).detach()
