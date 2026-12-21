import unittest

import torch

from .routes import FAMILIES, Routes, encode, decode, future, select, choose, continuation
from .executor import relative
from .route_eval import Follow
from .route_dm import credit, Router, option_prior, optimize, routing_changes, option_draw
from .route_report import travel, paths, age_at_decision, memory_probe, reversals
from .slow import tokens
from .rl_dm_routes import cell, chains
import numpy as np


class RouteTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(6305)

    @torch.no_grad()
    def test_truncation_matches_recomputed_features(self):
        x = torch.randn(4,968,512)
        net = Routes('mean').eval()
        def mode(z):
            return decode(net(tokens(z))[1][:,-1])
        full = mode(x)
        probe = memory_probe(net,tokens(x),torch.ones(4,1),full)
        for past in (0,4,30):
            other = mode(x[:,-8-16*past:])
            expected = (full[...,:2]-other[...,:2]).norm(dim=-1).mean()
            self.assertAlmostEqual(probe[str(past)]['route_change'],float(expected),delta=1e-4)

    def test_deferral_controls(self):
        post = torch.tensor([.15,.45,.4]).log().expand(8192,-1)
        prior = torch.tensor([.65,0.,.35]).log().expand_as(post)
        def choices(method):
            return option_draw(post,prior,torch.Generator().manual_seed(7),method)
        original,mode,gate = [choices(m) for m in (None,'mode','gate')]
        self.assertTrue(torch.equal(mode==2,original==2))
        self.assertFalse((mode==0).any())
        self.assertFalse((gate==1).any())
        self.assertAlmostEqual(float((gate==2).float().mean()),.4,delta=.025)

    def test_age_resets_after_death(self):
        deaths = np.array([[0,1],[0,0],[1,0],[0,0]])
        np.testing.assert_array_equal(age_at_decision(deaths),[[0,0],[1,0],[2,1],[0,2]])

    def test_quick_reversals_exclude_discontinuities(self):
        x = np.zeros((10,2,2))
        x[1,:,0] = 1
        x[8,:,1] = 2
        live = np.ones((9,2),bool)
        live[7,0] = False
        r = reversals(x,live)
        np.testing.assert_array_equal(r['reverted'],[1,2])
        np.testing.assert_array_equal(r['boundary_changes'],[2,3])
        np.testing.assert_array_equal(r['interior_changes'],[1,1])

    def test_route_support_depends_on_direction_and_continuity(self):
        x = np.arange(25)*24.
        pose = np.zeros((len(x),3,2))
        pose[:,:,0] = np.stack([x,x[::-1],x],1)
        live = np.ones((len(x)-1,3),bool)
        live[10,2] = False
        _,_,library = chains(cell(pose[:,:1]),live[:,:1])
        counts = paths(pose,live,library)
        np.testing.assert_array_equal(counts['paths'],[1,1,0])
        np.testing.assert_array_equal(counts['familiar'],[1,0,0])

    def test_committed_poses(self):
        pose = torch.randn(4,97,5).cumsum(1)
        pose[:,:,3] *= 5.
        p = future(pose,64)
        torch.testing.assert_close(p,decode(encode(p)),atol=.0002,rtol=1e-5)
        for t in range(4):
            q = continuation(p[:,0],t)
            expect = relative(pose[:,t*8:t*8+1],pose[:,t*8+8:33:8])
            torch.testing.assert_close(q[:,:4-t],expect,atol=.0002,rtol=1e-5)
            self.assertFalse(q[:,4-t:].any())

    def test_train_all(self):
        for arm in FAMILIES:
            net = Routes(arm)
            x = torch.randn(4,8,1536)
            y = torch.randn(4,8,20)
            labels = torch.randint(net.k,(4,8))
            loss = net.loss(x,y,labels)
            loss.backward()
            g = net.policy.memory.weight_hh_l0.grad
            self.assertTrue(torch.isfinite(g).all() and g.abs().sum()>0)
            logits,bank,_,_ = net(x)
            route = select(bank,choose(logits,0,None))
            self.assertEqual(route.shape,y.shape)

    def test_sampling_and_router_prior(self):
        raw = torch.tensor([[2.,1.,0.]]).expand(10000,-1)
        prior = option_prior(raw)
        out,_ = Router(3)(torch.zeros(len(raw),256),prior)
        torch.testing.assert_close(prior,out)
        idx = choose(out,1.,torch.Generator().manual_seed(7))
        torch.testing.assert_close(idx.bincount().float()/len(raw),prior.exp()[0],atol=.012,rtol=0)

    @torch.no_grad()
    def test_hold_and_refresh(self):
        net = Routes('fine').eval()
        net.templates.normal_(0,.25)
        agent = Follow(net,torch.randn(3,64,512),.85,4,43)
        actual = [agent(torch.randn(3,512)) for _ in range(33)]
        for t in range(32):
            torch.testing.assert_close(actual[t],continuation(actual[0],t//8))
        self.assertEqual(agent.age,1)

    def test_temporal_credit(self):
        reward = torch.zeros(64,5)
        reward[31] = 1
        adv = credit(reward,torch.zeros(2,5),2)
        torch.testing.assert_close(adv[0],torch.full((5,),.97**(31/16)))
        self.assertFalse(adv[1].any())

    @torch.no_grad()
    def test_deferral_can_change_without_reranking(self):
        router = Router(8)
        rows = [(torch.randn(7,256),option_prior(torch.randn(7,8)))]
        router.actor.bias[-1] += 1
        out = routing_changes(router,rows)
        self.assertGreater(out['gate_kl'],.04)
        self.assertLess(out['conditional_tv'],1.e-5)
        self.assertLess(abs(out['route_kl']),1.e-5)
        router.actor.bias[0] += 3
        self.assertGreater(routing_changes(router,rows)['conditional_tv'],.05)

    def test_motion_never_crosses_death(self):
        x = np.zeros((65,3,5))
        x[:,0,0] = 4*np.arange(65)
        x[:,1,0] = 4*np.abs(np.arange(65)-32)
        valid = np.ones((64,3),dtype=bool)
        valid[32,2] = False
        out = travel(x,valid)
        np.testing.assert_array_equal(out['pieces'],[1,1,0])
        np.testing.assert_array_equal(out['straight'],[1.,0.,0.])
        np.testing.assert_array_equal(out['retrace'],[0.,1.,0.])

    def test_rollout_likelihood_and_update(self):
        g = torch.Generator().manual_seed(8)
        m = Router(8)
        opt = torch.optim.AdamW(m.parameters(),lr=.00065)
        rows = []
        with torch.no_grad():
            for _ in range(5):
                x = torch.randn(16,256)
                base = option_prior(torch.randn(16,8))
                p,v = m(x,base)
                a = choose(p,1.,g)
                rows.append((x,base,a,p.gather(1,a[:,None])[:,0],v))
        hist = optimize(m,opt,rows,torch.randn(80,16),1,g)
        self.assertEqual(len(hist),4)
        self.assertGreater(float(m.actor.weight.detach().abs().max()),0.)
