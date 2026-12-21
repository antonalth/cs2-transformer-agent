"""Backpropagate through a long plan while keeping the visual working set bounded."""
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .squad65 import mean
from .squad67 import TeamPolicy,targets,team_cost
from .squad69 import spatial_loss
from .single import CHANNELS
from .teacher import Chunk

TILE = 384


def visual(net,inputs,tile=TILE,*,features_only=False):
    """Pack live seats, recomputing exactly the receptive field at each seam.

    One temporal block reaches back 15 frames. G has two, so each output needs
    at most 30 previous inputs. Prefix outputs are discarded before computing
    losses. Never join separate seats across the packed sequence boundary.
    """
    rgb,patches,motion,cut,idx,*audio,live,fresh = inputs
    if len(audio)>1:
        raise ValueError('expected one optional packed stereo tensor')
    overlap = len(net.trunk.blocks)*(net.trunk.c.context-1)
    def encode(x,p,m,c,*pcm):
        kw = {'sound':pcm[0][None]} if pcm else {}
        h,y = net.features(x[None],p[None],m[None],c[None],**kw)
        return h[0],y
    outputs,labels = [],[]
    for i in range(0,len(rgb),tile):
        start = max(0,i-overlap)
        part = slice(start,i+tile)
        args = (rgb[part],patches[part],motion[part],cut[part],*(x[part] for x in audio))
        if torch.is_grad_enabled():
            h,y = checkpoint(encode,*args,use_reentrant=False,preserve_rng_state=False)
        else:
            h,y = encode(*args)
        outputs.append(h[i-start:])
        if idx is None:
            labels.append(y[i-start:])
    features = torch.cat(outputs)
    if idx is not None:
        features = features.new_zeros(live.numel(),features.size(-1)).index_copy(0,idx,features)
    shape = (-1,5,live.size(-1))
    features = features.view(*live.shape,-1)
    if features_only:
        return features,torch.cat(labels) if labels else None
    p,v,z = TeamPolicy.forward(net,features.reshape(*live.reshape(shape).shape,-1),
                               live.reshape(shape),fresh.reshape(shape))
    return p.reshape(*live.shape,4,15),v.reshape(*live.shape,2),z,torch.cat(labels) if labels else None


def mouse_weights(mouse,ticks):
    distance = (mouse*ticks[...,None]).sum(-2).norm(dim=-1)
    # Use net degrees over the complete valid decision. Keep holds in the objective.
    return 1.+.5*((distance>1).float()+(distance>5).float()+(distance>15).float())


def imitation(p,action,ticks,scale=1.):
    raw = p.split(CHANNELS,-1)
    mouse = action[...,:2]
    base = Chunk.action_loss(raw,mouse,action.long(),ticks)
    weights = mouse_weights(mouse,ticks)
    n = ticks.sum().clamp_min(1)
    weights = weights*n/(weights[...,None]*ticks).sum().clamp_min(1)
    per_tick = F.smooth_l1_loss(raw[0],mouse,beta=.25,reduction='none').sum(-1)
    net = ((raw[0]-mouse)*ticks[...,None]).sum(-2).abs().sum(-1)
    delta = (per_tick*ticks).sum(-1)+.5*net
    return (base+((weights-1)*delta).sum()/n)*scale,base.detach()


def forecast(net,z,live,pose):
    xyz,look,goal,valid = targets(pose[None],z.size(2))
    knots = z[...,128:152].unflatten(-1,(4,6))
    pos = mean(F.smooth_l1_loss(knots[...,:3],xyz,beta=.15,reduction='none').mean(-1),valid[...,:4])
    view = mean(1-(knots[...,3:]*look).sum(-1),valid[...,:4])
    logits,paths = net.candidates(z[...,:128],live[None,:,::8])
    far,select,_ = team_cost(logits,paths,goal,valid[...,4:])
    return .35*(pos+view)+.20*far+.04*select


class Supervised(nn.Module):
    def __init__(self,net):
        super().__init__()
        self.net = net

    def forward(self,human,bot,scale):
        inputs,valid,action,pose = human
        p,v,z,_ = visual(self.net,inputs)
        bc,raw = imitation(p,action,valid[...,None].expand_as(action[...,0]),scale)
        plan = forecast(self.net,z,inputs[-2],pose)*scale
        data,ticks,a,labels = bot
        out,_,_,grid = visual(self.net,data)
        mask = torch.arange(4,device=p.device)<ticks[...,None]
        native,_ = imitation(out,a,mask)
        spatial = spatial_loss(self.net.image,grid,labels.flatten(0,1))
        loss = bc+native+plan+.5*spatial+0.*v.sum()
        return loss,torch.stack((loss,bc,native,plan,spatial,raw*scale)).detach()
