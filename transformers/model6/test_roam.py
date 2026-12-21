import unittest

import numpy as np
import torch

from .roam import (Continuous,Navigator,objectives,previous_commands,suffixes,preserve_ranking,
                   preference,future)
from .roam_live import Movement,EMPTY,GROUPS,DM_TRIALS
from .route_dm import option_prior,handoff_prior
from .routes import overlap_cost,encode
from .roam_report import measures,neighbors,phases


class RoamTest(unittest.TestCase):
    def test_idle_vs_blocked(self):
        x = np.zeros((3,321,5),dtype='f')
        x[0,:,0] = np.arange(321)*5.
        keys = np.zeros((3,320,2),dtype='i')
        keys[:2,:,0] = 1
        out = measures(x,keys,np.full(3,1280),x,np.array([],dtype='int64'))
        np.testing.assert_array_equal(out['jammed'],[0.,1.,0.])
        np.testing.assert_array_equal(out['stopped'],[0.,1.,1.])
        np.testing.assert_array_equal(out['cells'],[8.,0.,0.])
        np.testing.assert_array_equal(out['shared_cells'],[8.,0.,0.])
        np.testing.assert_array_equal(out['recall'],[1.,0.,0.])
        np.testing.assert_array_equal(out['walk20'],[400.,0.,0.])

    def setUp(self):
        torch.manual_seed(1)

    def test_group_coverage(self):
        cases = sum(GROUPS.values(),())
        self.assertEqual(len(cases),len(set(cases)))
        self.assertEqual(set(cases),set(EMPTY))

    def test_refresh_clock(self):
        x = np.zeros((33,1,2))
        x[8:16] = 1
        x[17:] = 2
        stats = phases(x,np.ones((32,1),bool),2)
        self.assertEqual(stats['selection'],(2,4))
        self.assertEqual(stats['continuation'],(1,4))
        self.assertEqual(stats['interior'],(0,24))

    def test_match_uses_initial_pose_and_same_side_only(self):
        x = np.zeros((5,321,5))
        x[0,1:] = 900
        x[:,0,3] = [359,35,0,10,5]
        x[2,0,0] = 100
        x[4,0,2] = 60
        matched = list(neighbors(x,np.array([2,2,2,3,2]),np.zeros((1,321,5)),[2]))
        np.testing.assert_array_equal(matched[0],[0])

    def test_entropy_control(self):
        x,y = torch.randn(4,16,8),torch.randn(4,16,8)
        z = preserve_ranking(x,y)
        torch.testing.assert_close(y.sort().values,z.sort().values)
        torch.testing.assert_close(x.argsort(),z.argsort())

    def test_overlap_and_life_boundary(self):
        x = torch.zeros(3,4,5)
        x[:,:,0] = torch.arange(1,5)*50.
        bank = encode(torch.stack([x,-x],1))
        cost = overlap_cost(x,bank,2)
        torch.testing.assert_close(cost[:,0],torch.zeros(3))
        self.assertTrue((cost[:,1]>0).all())
        logits = torch.zeros(3,2)
        selected = torch.tensor([True,False,True])
        reset = torch.tensor([False,False,True])
        p = handoff_prior(logits,bank,DM_TRIALS['both'],selected,x,reset).exp()
        torch.testing.assert_close(p.sum(1),torch.ones(3))
        torch.testing.assert_close(p[2],option_prior(logits)[2].exp())
        self.assertGreater(p[0,0],p[0,1])
        torch.testing.assert_close(p[1,0],p[1,1])
        self.assertGreater(p[1,-1],p[0,-1])
        torch.testing.assert_close(.65*p[0,-1]+.35*p[1,-1],torch.tensor(.35))

    def test_targets_and_end_mask(self):
        pos = torch.zeros(2,401,5)
        pos[:,:,0] = torch.arange(401)
        far,ok = objectives(pos,352)
        torch.testing.assert_close(far[0,0,:,0],torch.tensor([80.,160.,320.]))
        torch.testing.assert_close(ok.sum(0),torch.tensor([41,31,11]))
        near = future(pos,352)
        fixed = torch.randn(2,44,8,20)
        a = preference(fixed,near,far,ok)
        torch.testing.assert_close(a,preference(fixed,near,far,ok.expand(2,-1,-1)))
        b = preference(fixed,near,far.masked_fill(~ok[...,None],-3000.),ok)
        torch.testing.assert_close(a,b)
        torch.testing.assert_close(a.sum(-1),torch.ones(2,44))

    def test_planner_training(self):
        pos = torch.randn(2,401,5)
        x = torch.randn(2,44,1536)
        model = Navigator()
        model.templates.normal_(0.,.35)
        far,mask = objectives(pos,352)
        loss,_ = model.objective(x,future(pos,352),far,mask,True)
        loss.backward()
        for layer in (model.goals,model.quality[-1],model.delta,model.rank):
            self.assertGreater(layer.weight.grad.norm(),0)
        model.eval()
        _,bank,_,_ = model(x)
        model.ranked = True
        torch.testing.assert_close(model(x)[1],bank)

    def test_causal_execution_and_gradients(self):
        h = torch.randn(3,32,512)
        path = torch.randn(3,4,4,5)
        y = torch.zeros(3,32,4,11)
        y[...,2:4] = torch.randint(0,3,(3,32,4,2))
        prev = previous_commands(y)
        self.assertTrue((prev[:,0]==3).all())
        torch.testing.assert_close(prev[:,1:],y[:,:-1,-1,2:4].long())
        clipped = suffixes(path,torch.arange(4)[None])
        self.assertFalse(clipped[:,-1,1:].any())
        for kind in ('prev','carry'):
            model = Continuous(kind)
            loss,_ = model.objective(h,path,y,True)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            phase = torch.arange(32)[None].expand(3,-1)%8
            p = clipped.repeat_interleave(8,dim=1)
            whole,_ = model.sequence(h,p,phase,prev)
            first,s = model.sequence(h[:,:13],p[:,:13],phase[:,:13],prev[:,:13])
            tail,_ = model.sequence(h[:,13:],p[:,13:],phase[:,13:],prev[:,13:],s)
            for x,a,b in zip(whole,first,tail):
                torch.testing.assert_close(x,torch.cat([a,b],1),rtol=1e-4,atol=1e-5)

    def test_confirm_dwell_and_respawn(self):
        for kind,target in [('confirm',[0,0,0,0,1,2]),('dwell',[0,1,1,1,1,2])]:
            rule = Movement(kind)
            for i,v in enumerate([0,1,0,1,1,2]):
                u = torch.ones(1,4,11)
                u[...,2] = v
                a = rule(u,torch.tensor([i in (0,5)]))
                self.assertTrue((a[...,2]==target[i]).all())
                torch.testing.assert_close(a[...,:2],u[...,:2])
                torch.testing.assert_close(a[...,3:],u[...,3:])

    def test_soft_hold_rng(self):
        x = torch.zeros(4096,4,11)
        fresh = torch.zeros(len(x),dtype=torch.bool)
        filt = Movement('soft',31)
        before = torch.random.get_rng_state()
        filt(x,fresh)
        filt(x+1,fresh)
        out = filt(x,fresh)
        self.assertAlmostEqual(float(out[:,0,2].mean()),2/3,delta=.03)
        self.assertTrue(torch.equal(before,torch.random.get_rng_state()))
        self.assertTrue(torch.equal(filt(x,~fresh),x))
