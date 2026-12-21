"""Shared lightweight team HUD for offline replay and cs2.c. Inputs stay in renderer."""
import numpy as np
import torch

from .team_env import PRIORS


class TeamHUD:
    def __init__(self, device):
        # A fixed north-up occupancy outline from training series only.
        with np.load(PRIORS) as bank:
            roads = bank['pos'].sum(0).reshape(48, 48).T[::-1] > 0
        self.radar = torch.tensor(np.where(roads, 88, 23), device=device,
                                  dtype=torch.uint8)[..., None]
        self.colors = torch.tensor([[255,204,74], [91,190,255]], device=device, dtype=torch.uint8)
        self.white = torch.tensor([248,248,248], device=device, dtype=torch.uint8)
        self.dot = torch.tensor([[0,0],[1,0],[0,1],[-1,0],[0,-1]], device=device)
        self.tag = torch.tensor([[-2,-2],[-1,-1],[0,0],[1,-1],[2,-2]], device=device)
        self.badge = torch.tensor([[[-3,-2],[-2,-2],[-1,-2],[0,-2],[1,-2],[2,-2],[3,-2],
                                    [0,-1],[0,0],[0,1],[0,2]],
                                   [[2,-2],[1,-2],[0,-2],[-1,-2],[-2,-1],[-2,0],[-2,1],
                                    [-1,2],[0,2],[1,2],[2,2]]], device=device)

    def __call__(self, rgb, players, ids, hits=None):
        b = torch.arange(len(rgb), device=rgb.device)
        me = players[b, ids]
        side = (me[:,6].long()-2).clamp(0,1)
        color = self.colors[side]
        ally = ((players[...,6] == me[:,None,6]) & (players[...,7] > 0)
                & (torch.arange(players.size(1), device=rgb.device) != ids[:,None]))
        rgb[:,5:53,4:52] = self.radar
        if hits is not None:
            hits[:,5:53,4:52] = 0
            hits[:,225:233,156:164] = 0
            saved = hits[:,0,0].clone()
        pos = (players[...,:2] / 192).floor().long().clamp(-24,23)
        x, y = pos.unbind(-1)
        # Invalid writes go to a dedicated corner which is restored afterwards.
        corner = rgb[:,0,0].clone()

        def paint(x, y, show, mark):
            px = torch.where(show[...,None], x[...,None]+mark[:,0], 0)
            py = torch.where(show[...,None], y[...,None]+mark[:,1], 0)
            rgb[b[:,None,None], py, px] = color[:,None,None]

        paint(28+x, 28-y, ally, self.dot)
        rgb[b[:,None], 28-y[b,ids,None]+self.dot[:,1], 28+x[b,ids,None]+self.dot[:,0]] = self.white
        dx,dy,dz = (players[...,:3]-me[:,None,:3]).unbind(-1)
        yaw, pitch = torch.deg2rad(me[:,3:5]).unsqueeze(1).unbind(-1)
        flat = dx*yaw.cos()+dy*yaw.sin()
        up = dz + 16 + (me[:,None,5]-players[...,5])*18
        depth = flat*pitch.cos()-up*pitch.sin()
        u = (160+160*(dx*yaw.sin()-dy*yaw.cos())/depth.clamp_min(1)).round().long()
        v = (115-160*(flat*pitch.sin()+up*pitch.cos())/depth.clamp_min(1)).round().long()
        show = ally & (depth>40) & (u>=3) & (u<317) & (v>22) & (v<221) & ((u>54)|(v>54))
        paint(u,v,show,self.tag)
        rgb[:,0,0] = corner
        if hits is not None:
            hits[:,0,0] = saved
        glyph = self.badge[side]
        rgb[:,225:233,156:164] = 30
        rgb[b[:,None],229+glyph[...,1],160+glyph[...,0]] = color[:,None]
        return rgb
