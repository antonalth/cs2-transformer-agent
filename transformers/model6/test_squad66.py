import unittest

import torch

from .squad65 import supervised
from .squad66 import Joint, Live66, compress


class TeamTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(6600)
        self.x = torch.randn(2,5,64,519)
        self.live = torch.ones(2,5,64,dtype=torch.bool)
        self.live[0,3,14:28] = False
        self.live[0,4,8:25] = False
        self.live[1,:,55:] = False

    def test_compression(self):
        x = torch.arange(8.).reshape(1,8,1)
        cut = torch.zeros(1,8,dtype=torch.bool)
        self.assertEqual(compress(x,cut).tolist(),[[7.,6.,3.5]])
        cut[0,4] = True
        self.assertEqual(compress(x,cut).tolist(),[[7.,6.,5.5]])
        cut[0,7] = True
        self.assertEqual(compress(x,cut).tolist(),[[7.,0.,7.]])

    @torch.no_grad()
    def test_append_equal_to_replay(self):
        net = Joint('joint').eval()
        fresh = torch.zeros_like(self.live)
        fresh[0,0,9] = fresh[0,1,16] = fresh[0,2,47] = True
        for comm in (True,False):
            ctl = Live66(net,2,comm)
            p,v,z = net(self.x,self.live,fresh,comm=comm)
            for i in range(64):
                x,y = ctl(self.x[:,:,i].flatten(0,1),self.live[:,:,i].flatten(),fresh[:,:,i].flatten())
                torch.testing.assert_close(x,p[:,:,i].flatten(0,1),atol=1e-5,rtol=1e-5)
                torch.testing.assert_close(y,v[:,:,i].flatten(0,1))
                if i%8==0:
                    torch.testing.assert_close(ctl.z,z[:,:,i//8].flatten(0,1),atol=1e-5,rtol=1e-5)

    @torch.no_grad()
    def test_causal_and_ownership(self):
        for arm in ('joint','individual'):
            net = Joint(arm).eval()
            p = net(self.x,self.live)[0]
            x = self.x.clone()
            x[0,4,32:] *= -1
            q = net(x,self.live)[0]
            self.assertTrue(torch.equal(p[1],q[1]))
            self.assertTrue(torch.equal(p[0,0,:33],q[0,0,:33]))
            self.assertEqual(torch.equal(p[0,0],q[0,0]),arm=='individual')
            x = self.x.clone()
            x[~self.live] *= -1
            y = net(x,self.live)[0]
            self.assertTrue(torch.equal(p[self.live],y[self.live]))
            ids = [2,0,4,1,3]
            torch.testing.assert_close(p[:,ids],net(self.x[:,ids],self.live[:,ids])[0],
                                       atol=1e-5,rtol=1e-5)

    def test_losses(self):
        net = Joint('forecast')
        pose = torch.ones(2,5,544,9)
        pose[:,:,:64,7] = self.live.float()
        action = torch.zeros(2,5,64,4,11)
        bc,aux,_ = supervised(net,(self.x,pose,action,self.live))
        (bc+.35*aux).backward()
        for m in (net.planner.layers[0].qkv,net.peer,net.slow.embedding[1],net.action):
            self.assertGreater(float(m.weight.grad.abs().sum()),0.)
        # A player with no teammates has no peer training target.
        self.assertEqual(net.peer_loss(torch.randn(2,1,8,128),pose[:,:1]).item(),0.)

    def test_replacement_is_same_side_other_series(self):
        from .rl_squad66_probe import donor_rows
        meta = [(i//2,str(i),1,0,i%2) for i in range(8)]
        live = torch.ones(8,5,32,dtype=torch.bool)
        live[0,:,16:] = False
        ix = donor_rows(meta,live)
        self.assertTrue(((torch.arange(8)[:,None]%2)==ix%2).all())
        self.assertFalse(((torch.arange(8)[:,None]//2)==ix//2).any())
        self.assertTrue(live[ix,torch.arange(5)][live].all())

    @torch.no_grad()
    def test_entire_round_cache(self):
        from .squad66 import MAX_GROUPS
        net = Joint('joint').eval()
        mem = net.planner.cache(1)
        x = torch.randn(1,5,MAX_GROUPS,256)
        live = torch.ones(x.shape[:3],dtype=torch.bool)
        reset = torch.zeros_like(live)
        reset[...,0] = True
        expected = net.planner(x,live,reset,True)
        for start in range(0,MAX_GROUPS,24):
            part = slice(start,start+24)
            got = net.planner(x[:,:,part],live[:,:,part],reset[:,:,part],True,mem,start)
            torch.testing.assert_close(got,expected[:,:,part],atol=1e-5,rtol=1e-5)

    def test_route_rate_and_labels(self):
        from .rl_squad66_routes import Routes, TRIALS, pool
        x = self.x[:1]
        pose = torch.randn(1,5,64+240,9)
        pose[...,7] = 100
        for pair in TRIALS:
            for mode in pair:
                token,t,rate = pool(x,mode)
                self.assertEqual(t[::rate].tolist(),[0,16,32,48])
                y = x.clone()
                y[:,:,32:] += 1
                torch.testing.assert_close(token[:,:,t<32],pool(y,mode)[0][:,:,t<32])
                net = Routes(mode)
                with torch.no_grad():
                    self.assertTrue(torch.isfinite(net(x,pose)))
                    result = net.eval()(x,pose)
                self.assertEqual(result.shape,(1,5,6))
                self.assertTrue((result[0,0]==20).all())

    def test_probe_inputs(self):
        from .rl_squad66_vision import Readout, evaluate
        data = (self.x[:,0,:,:512],self.x[:,0,:,512:],torch.randn(2,64,12,128),
                torch.zeros(2,64,2,dtype=torch.long),torch.randn(2,64,2))
        score = evaluate(Readout(),data)
        self.assertEqual(score['boundary']['n'],6)
        self.assertEqual(score['all']['n'],96)
        net = Readout(recurrent=True)
        before = net(*data[:3])[0]
        data[2][:,32:] *= -1
        after = net(*data[:3])[0]
        torch.testing.assert_close(before[:,:32],after[:,:32])
        self.assertFalse(torch.equal(before,after))

    def test_rolling_retains_valid_history(self):
        from .single_live import Eyes
        eye = Eyes.__new__(Eyes)
        eye.reset = torch.tensor([True,False])
        eye.boundary = torch.zeros_like(eye.reset)
        eye.t = 16
        eye.observe = lambda: (self.x,self.x,None)
        eye.rolling = True
        eye.controls()
        self.assertEqual(eye.boundary.tolist(),[True,False])
        eye.rolling = False
        eye.t = 32
        eye.controls()
        self.assertTrue(eye.boundary.all())
