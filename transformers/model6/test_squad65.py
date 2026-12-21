import unittest

import numpy as np
import torch

from .squad65 import LivePlan, Squad, labels, supervised
from .squad65_ppo import returns
from .rl_squad65_report import donor_indices, motion
from .squad65_hud import TeamHUD


class SquadTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(65)
        self.feats = torch.randn(2,5,64,519)
        self.live = torch.ones(2,5,64,dtype=torch.bool)
        self.live[0,3:,21:] = False
        self.live[1,:,55:] = False

    def test_stream(self):
        net = Squad('team_rich').eval()
        step = LivePlan(net,2)
        fresh = torch.zeros_like(self.live)
        fresh[:,:,0] = True
        fresh[0,0,9] = fresh[0,1,16] = fresh[0,0,32] = fresh[0,2,47] = True
        with torch.no_grad():
            p,v,z = net(self.feats,self.live,fresh)
            for i in range(64):
                x,y = step(self.feats[:,:,i].flatten(0,1),self.live[:,:,i].flatten(),fresh[:,:,i].flatten())
                torch.testing.assert_close(x,p[:,:,i].flatten(0,1),atol=1e-5,rtol=1e-5)
                torch.testing.assert_close(y,v[:,:,i].flatten(0,1))
            self.assertTrue(torch.isfinite(z).all())

    def test_causal(self):
        for arm in ('team_base','solo_rich'):
            net = Squad(arm).eval()
            x = self.feats.clone()
            x[0,4,:] *= -1
            a = net(self.feats,self.live)[0]
            b = net(x,self.live)[0]
            self.assertTrue(torch.equal(a[1],b[1]))
            self.assertTrue(torch.equal(a[0,0,0],b[0,0,0]))
            self.assertEqual(torch.equal(a[0,0],b[0,0]),not net.connected)
            x = self.feats.clone()
            x[~self.live] *= -1
            c = net(x,self.live)[0]
            self.assertTrue(torch.equal(a[self.live],c[self.live]))

    def test_team_reordering(self):
        order = [4,2,1,3,0]
        net = Squad('team_rich').eval()
        a = net(self.feats,self.live)
        b = net(self.feats[:,order],self.live[:,order])
        for x,y in zip(a,b):
            torch.testing.assert_close(x[:,order],y,atol=1e-5,rtol=1e-5)

    def test_swapped_messages_preserve_masks(self):
        mask = torch.rand(12,9,5)>.5
        donor = donor_indices(mask)
        self.assertTrue(mask.gather(0,donor)[mask].all())
        self.assertFalse(((donor==torch.arange(len(mask))[:,None,None]) &
                          mask & (mask.sum(0)>1)).any())

    def test_hud_ignores_opponents_and_dead_seats(self):
        from unittest.mock import patch
        from contextlib import nullcontext
        with patch('numpy.load',return_value=nullcontext({'pos':np.ones((2,48*48))})):
            hud = TeamHUD('cpu')
        players = torch.zeros(1,10,9)
        players[0,:5,6] = 2
        players[0,5:,6] = 3
        players[...,7] = 100
        players[0,4,7] = 0
        def display():
            return hud(torch.zeros(1,240,320,3,dtype=torch.uint8),players,torch.tensor([0]))
        initial = display()
        players[0,4:,0] = 640.
        torch.testing.assert_close(display(),initial)
        players[0,2,0] = 640.
        self.assertFalse(torch.equal(display(),initial))

    def test_credit_after_death(self):
        tr = torch.zeros(1,5,16,18)
        tr[:,:,0:3,12] = 4
        tr[:,0,2,11] = 1
        tr[:,1:,3:,12] = 4
        tr[:,:,-1,14] = 1
        reward,adv = returns(tr,torch.zeros(1,5,16,2))
        self.assertTrue(torch.isfinite(adv).all())
        self.assertLess(float(reward[0,0,2,0]),0.)
        self.assertGreater(float(reward[0,0,2,1]),1.)

    def test_retention_uses_the_same_valid_ticks(self):
        from .rl_single_fit import distill
        x = torch.randn(2,5,16,4,15,requires_grad=True)
        mask = self.live[:,:,20:36]
        ref = torch.randn_like(x)
        loss = distill(x[mask][None],ref[mask][None])
        loss.backward()
        self.assertEqual(float(x.grad[~mask].abs().sum()),0.)
        self.assertGreater(float(x.grad[mask].abs().sum()),0.)

    def test_motion_ignores_respawn_jump(self):
        pose = np.zeros((5,128,5))
        pose[:,64:,0] = 2000.
        pose[:,64:,3] = 178.
        live = np.ones((5,128),bool)
        fresh = np.zeros_like(live)
        fresh[:,64] = True
        keys = np.zeros((5,128,2))
        keys[:,10,1] = 1
        row = motion(pose,keys,live,fresh,live)
        self.assertEqual(row['distance'],0)
        self.assertEqual(row['camera'],0)
        self.assertEqual(row['reverts'],5)

    def test_forecast(self):
        pose = torch.zeros(2,5,544,9)
        pose[...,7] = 100
        pose[:,:,17:,7] = 0
        pose[:,:,4,3] = 90
        rel,view,area,ok = labels(pose,4)
        torch.testing.assert_close(view[0,0,0,0],torch.tensor([0.,-1.,0.]))
        self.assertEqual(ok[0,0,0].sum(),4)
        self.assertTrue((area>=0).all())
        for arm in ('team_rich','solo_base'):
            net = Squad(arm)
            action = torch.zeros(2,5,64,4,11)
            batch = self.feats,pose,action,pose[:,:,:64,7]>0
            bc,aux,_ = supervised(net,batch)
            (bc+aux).backward()
            self.assertTrue(torch.isfinite(net.slow.memory.weight_ih_l0.grad).all())
            self.assertGreater(net.forecast.weight.grad.norm(),0)
            if net.connected:
                self.assertGreater(net.exchange.weight.grad.norm(),0)
