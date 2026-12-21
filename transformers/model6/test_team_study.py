import unittest

import torch
from torch import nn

from .policy import stereo_encoder
from .squad66 import TeamMemory
from .team_study_net import weights, AttentionGate, BranchBlock, DeepWave, Spectral, StereoLevel, build
from .quick_sensory import build as pilot


class StudyTests(unittest.TestCase):
    def test_null(self):
        scores = torch.zeros(3,4,1200,requires_grad=True)
        s = torch.zeros(4,requires_grad=True)
        w = weights(scores,s)
        torch.testing.assert_close(w.sum(-1),torch.full((3,4),.5))
        self.assertTrue((weights(scores,s+15).sum(-1)<1e-5).all())
        w.sum().backward()
        self.assertTrue((s.grad<0).all())

    def test_stereo_shapes(self):
        level = StereoLevel(stereo_encoder(192)[:4])
        a = torch.randn(4,2,1600)
        torch.testing.assert_close(level(a)[:,-2:],-level(a.flip(1))[:,-2:])
        for encoder in (stereo_encoder(192)[:4],DeepWave(),Spectral(),level):
            pcm = torch.randn(4,2,1600,requires_grad=True)
            out = encoder(pcm)
            self.assertEqual(out.shape,(4,96,24))
            self.assertGreater(float((out-encoder(pcm.flip(1))).detach().norm()),0)
            out.square().mean().backward()
            self.assertTrue(torch.isfinite(pcm.grad).all())
            self.assertGreater(pcm.grad[:,:,100:].norm(),0)
            y = encoder(torch.zeros_like(pcm))
            self.assertTrue(torch.isfinite(y).all())

    def test_team_attention(self):
        for mode in ('head','channel','branch','sink'):
            net = TeamMemory(width=64,layers=2,heads=4)
            for i,b in enumerate(net.layers):
                if mode=='sink':
                    b.silent_key = nn.Parameter(torch.randn(1,b.c.kv,1,b.c.dim))
                elif mode=='branch':
                    net.branches = 4
                    net.layers[i] = BranchBlock(b)
                else:
                    net.layers[i] = AttentionGate(b,mode=='channel')
            x = torch.randn(1,5,8,64)
            alive = torch.ones(1,5,8,dtype=torch.bool)
            alive[0,2,3:5] = False
            cut = ~alive
            y = net(x,alive,cut,True)
            y[...,0].sum().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()))
            with torch.no_grad():
                cache = net.cache(1,groups=8)
                z = torch.cat([net(x[:,:,i:i+1],alive[:,:,i:i+1],cut[:,:,i:i+1],True,cache,i)
                               for i in range(8)],2)
                torch.testing.assert_close(y,z,atol=1e-5,rtol=1e-5)
                new = x.clone()
                new[:,:,6:] = 0
                new[:,2,3:5] = 90
                torch.testing.assert_close(net(new,alive,cut,True)[:,:,:6],y[:,:,:6])

    @torch.no_grad()
    def test_direct_control(self):
        n = 5
        a = pilot('direct',123).eval()
        b = build('direct',123).eval()
        rgb = torch.randint(0,256,(n,240,320,3),dtype=torch.uint8)
        inputs = (rgb,torch.randn(n,300,384),torch.randn(n,440),torch.randn(n,30,40,6),torch.randn(n,2,1600))
        v = a.encode(*inputs)
        torch.testing.assert_close(v,b.encode(*inputs))
        args = (torch.randn(n,2496),torch.randn(n,128),*v[1:],torch.ones(n,dtype=torch.bool))
        torch.testing.assert_close(a.act(*args),b.act(*args))
        for name,p in a.named_parameters():
            torch.testing.assert_close(p,b.get_parameter(name),atol=0,rtol=0)
        wide = build('null_xy_wide',123).eval()
        self.assertEqual(wide.sem[1].out_features,192)
        self.assertEqual([x.shape for x in wide.encode(*inputs)],[x.shape for x in v])

    @torch.no_grad()
    def test_slim_personal(self):
        net = build('direct_solo_slim_sink',123).eval()
        self.assertEqual(net.planner.cache(1,groups=3).shape[0],3)
        alive = torch.ones(1,5,3,dtype=torch.bool)
        h = torch.randn(1,5,3,2496)
        z = net.plans(h,alive,~alive)
        h[:,1:] = 0
        torch.testing.assert_close(z[:,0],net.plans(h,alive,~alive)[:,0])

    @torch.no_grad()
    def test_long_replay_matches_short(self):
        from .team_study_full import sensory
        from .quick_team import flow
        # A seat boundary, a padded tail and multiple temporal recomputation seams.
        t = 24
        net = build('null_xy_head_spec',303).eval()
        live = torch.ones(5,t,dtype=torch.bool)
        live[0,16:] = False
        cut = torch.zeros_like(live)
        cut[:,0] = True
        idx = live.flatten().nonzero()[:,0]
        rgb = torch.randint(0,256,(5*t,240,320,3),dtype=torch.uint8)
        pcm = torch.randn(5*t,2,1500)
        p = torch.randn(5*t,300,384)
        m = torch.randn(5*t,440)
        batch = dict(live=live[None],fresh=cut[None],patches=p,motion=m,pcm=pcm,rgb=rgb,
                     flow=flow(rgb,cut.flatten()))
        u,z,_ = net(batch)
        us,zs,_ = sensory(net,(rgb[idx],p[idx],m[idx],cut.flatten()[idx],idx,pcm[idx],live,cut),tile=32)
        torch.testing.assert_close(z,zs,atol=5e-5,rtol=5e-5)
        torch.testing.assert_close(u[0][live],us[live],atol=5e-5,rtol=5e-5)
