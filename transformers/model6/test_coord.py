"""Regression tests for two time scales, four native movement ticks and duel metrics."""
import unittest
from types import SimpleNamespace
import numpy as np
import torch

from .dm_temporal import TemporalHead
from .rl_coord import Learner, Scorer, handoff, categorical, clipped, TEMP, RANK
from .rl_coord_report import contacts, assignments, contrast
from .roam import Continuous, Navigator
from .route_dm import option_prior, Router


class JointTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(63)
        self.slow = Navigator(ranked=True).eval().requires_grad_(False)
        self.fast = Continuous('carry').eval().requires_grad_(False)
        self.head = TemporalHead().requires_grad_(False)

    def test_scoring(self):
        inputs = torch.randn(4,1,1536)
        logits,_,h,_ = self.slow(inputs)
        prior = option_prior(logits[:,0],RANK.temp)
        ref = Router(8)(h[:,0],prior)[0]
        adapted = Scorer(self.slow)
        lp,v = adapted(h[:,0],prior)
        torch.testing.assert_close(lp,ref)
        self.assertEqual(v.shape,(4,2))
        (-lp[:,0].mean()).backward()
        for module in (adapted.defer,adapted.rank,adapted.quality[0]):
            self.assertGreater(float(module.weight.grad.norm()),0.)
        self.assertTrue(all(p.grad is None for p in self.slow.parameters()))

    def test_identical_first_forward_and_training(self):
        stack = SimpleNamespace(slow=self.slow,fast=SimpleNamespace(net=self.fast),
                                base=SimpleNamespace(head=self.head))
        h = torch.randn(11,3,512)
        x = torch.randn(11,3,self.head.context)
        temporal,v,_ = self.head(h,x)
        net = Learner(stack)
        extra = torch.randn(11,3,10)
        _,_,keys,mu,values = net(torch.randn(1,3,256),h,h,torch.cat([x,extra],-1))
        torch.testing.assert_close(mu,temporal)
        torch.testing.assert_close(values,v)
        orig = self.fast.output(h,torch.zeros(11,3,4,5))
        torch.testing.assert_close(keys,torch.stack(orig[1:3],-2))
        self.assertEqual(keys.shape,(11,3,4,2,3))
        (mu.sum()+keys.sum()).backward()
        self.assertIsNotNone(net.keys.weight.grad)
        self.assertIsNotNone(net.temporal.actor.weight.grad)
        self.assertTrue(all(p.grad is None for p in self.fast.parameters()))

    def test_deferred_and_truncated_actions(self):
        context = handoff(torch.ones(3,4,5),torch.tensor([True,False,True]),torch.tensor([[2,0],[1,1],[0,2]]))
        self.assertEqual(tuple(context.shape),(3,10))
        self.assertEqual(int(context[1].count_nonzero()),0)
        self.assertFalse(torch.equal(context[0],context[2]))
        par = torch.randn(3,4,2,3,requires_grad=True)
        picked = torch.randint(0,3,(3,4,2))
        logp = categorical((par/TEMP).log_softmax(-1),picked).sum(-1)
        valid = torch.arange(4)<torch.tensor([4,4,2])[:,None]
        delta = ((logp-logp.detach())*valid).sum(-1)
        clipped(delta,torch.ones(3),context[:,0].bool()).backward()
        self.assertEqual(int(par.grad[1].count_nonzero()),0)
        self.assertEqual(int(par.grad[2,2:].count_nonzero()),0)
        self.assertGreater(float(par.grad[0].norm()),0.)

    def test_sighting_outcomes(self):
        r = np.zeros((40,2,6),dtype='f')
        r[...,5] = 4
        r[0:2,0,0] = 1
        r[2,0,4] = 1
        r[3,0,1] = r[3,0,3] = 1  # next life
        r[1,1,0] = r[34,1,0] = 1
        r[15,1,1] = r[16,1,3] = 1
        used = np.zeros((40,2),bool)
        used[0,1] = True
        used[2,0] = True  # dying on a route should not count a return on respawn
        used[6,1] = True
        c = contacts(r,used)
        for k,expected in dict(sightings=[1,2],n=[1,1],damage=[0,1],kill=[0,1],
                               first_damage=[0,1],death=[1,0],after_route_n=[0,1],
                               multiple=[0,1],immediate_return=[0,1],contact_switches=[1,3]).items():
            np.testing.assert_array_equal(c[k],expected)

    def test_assignment_includes_canceled_choices(self):
        r = np.zeros((32,2,6),dtype='f')
        # A player dies at the first choice, before it ever uses the route.
        r[0,0,4] = 1
        r[1,1,0] = r[16,1,0] = 1
        r[15,0,3] = 1
        r[18,1,3] = 1
        options = np.array([[2,8],[8,0]])
        x = assignments(dict(records=r),options,np.zeros((32,2),bool))
        y = contrast([x],np.array([[.5,.5]]))
        self.assertEqual(y['quiet']['n'],dict(route=1,defer=2))
        self.assertEqual(y['seen']['n'],dict(route=1,defer=0))
        self.assertEqual(y['quiet']['metrics']['deaths']['route'],1.)
        self.assertEqual(y['quiet']['metrics']['visible']['defer'],.5)
        self.assertEqual(y['quiet']['metrics']['ownership']['route'],0.)
