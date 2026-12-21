import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from .squad66 import Live66
from .squad67 import FUTURE,imitation
from .squad68 import Hybrid, ARMS, interval_loss
from .squad68_keys import KeyState, history


class TraceTests(unittest.TestCase):
    def test_view_rates_mask_respawns_and_wrap_angles(self):
        from .rl_squad68_report import summary
        trace = np.zeros((1,5,160,18))
        trace[...,12] = 4
        trace[:,:,-1,13] = 1
        trace[:,:,80,17] = 1
        trace[...,3] = (np.arange(160)+355)%360-180
        trace[:,:,80:,3] -= 90
        trace[:,:,:40,7] = 1
        a = np.zeros((1,5,160,2,2))
        a[...,0,0],a[...,1,0] = 2.,1.
        a[:,:,79] = 500.
        a[:,:,-1] = 500.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'a.npz'
            np.savez(path,trace=trace,angles=a,info=json.dumps(dict(seed=42,kind='dm')),start=[0])
            table = {}
            m = summary([path],table)['motion']
            self.assertEqual((m['raw'],m['decoded'],m['camera_deg_s']),(32.,16.,16.))
            self.assertEqual(m['visible'],dict(pairs=200,decoded=16.))
            self.assertEqual(m['other'],dict(pairs=590,decoded=16.))
            table[('dm',42)] = np.array([1])
            with self.assertRaises(AssertionError):
                summary([path],table)


class InterventionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(68)
        self.x = torch.randn(2,5,32,519)
        self.live = torch.ones(2,5,32,dtype=torch.bool)
        self.live[:,2,9:13] = False
        self.fresh = torch.zeros_like(self.live)
        self.fresh[0,4,19] = True
        self.pose = torch.randn(2,5,32+FUTURE,9)
        self.pose[...,7] = 100
        self.a = torch.zeros(2,5,32,4,11)
        self.a[...,2:4] = torch.randint(0,4,self.a[...,2:4].shape)

    @torch.no_grad()
    def test_bias_uses_delayed_plan(self):
        net = Hybrid(ARMS['intent']).eval()
        net.move_prior.weight.normal_(std=.1)
        p = net(self.x,self.live,self.fresh)[0]
        ctl = Live66(net,2)
        for t in range(32):
            a,_ = ctl(self.x[:,:,t].flatten(0,1),self.live[:,:,t].flatten(),self.fresh[:,:,t].flatten())
            torch.testing.assert_close(p[:,:,t].flatten(0,1),a,atol=2e-5,rtol=2e-5)

    def test_cross_life_and_tail_masking(self):
        for name in ('intent','integral'):
            net = Hybrid(ARMS[name])
            loss,_,p,z = imitation(net,(self.x,self.pose,self.a,self.live,self.live),return_policy=True)
            reg = interval_loss(p,z,self.a,self.live,net)
            changed = self.a.clone()
            changed[~self.live] = 12.
            changed[:,:,0] = 5.
            self.assertTrue(torch.equal(reg,interval_loss(p,z,changed,self.live,net)))
            (loss+reg).backward()
            self.assertTrue(torch.isfinite(reg))
            if name=='intent':
                self.assertGreater(net.move_prior.weight.grad.norm(),0)

    @torch.no_grad()
    def test_key_causality(self):
        net = Hybrid(ARMS['commit'])
        net.transitions.delta[-1].weight.normal_(std=.2)
        keys = torch.randint(0,3,(10,32,2))
        valid = self.live.flatten(0,1)
        prev,age = history(keys,valid)
        p = torch.randn(10,32,4,15)
        expected = net.transitions(p[:,:,0,2:8],prev,age)
        actor = KeyState(net.transitions)
        for i in range(32):
            step = actor.apply(p[:,i],torch.ones(10,dtype=torch.bool) if i==0 else ~valid[:,i-1])
            torch.testing.assert_close(step[:,0,2:8],expected[:,i])
            self.assertTrue(torch.equal(step[...,:2],p[:,i,:,:2]))
            u = torch.zeros(10,4,11)
            u[:,0,2:4] = keys[:,i]
            actor.record(u)

    def test_duration_training(self):
        net = Hybrid(ARMS['commit'])
        p = net(self.x,self.live)[0]
        net.transitions.loss(p,self.a,self.live).backward()
        self.assertGreater(net.transitions.delta[-1].weight.grad.norm(),0)
        self.assertIsNone(net.action.weight.grad)

    def test_information_paths(self):
        x = self.x[:,0,0]
        z = torch.randn(2,158,requires_grad=True)
        age = torch.ones(2,1)
        for name in ('flat','geometry','latent'):
            net = Hybrid(ARMS[name])
            p = net.act(x,z,age)[0]
            alt_h = torch.cat((-z[:,:128],z[:,128:]),-1)
            alt_route = torch.cat((z[:,:128],-z[:,128:]),-1)
            self.assertEqual(torch.equal(p,net.act(x,alt_h,age)[0]),name!='latent')
            self.assertEqual(torch.equal(p,net.act(x,alt_route,age)[0]),name!='geometry')
            if name=='geometry':
                p.sum().backward()
                self.assertIsNone(z.grad)
