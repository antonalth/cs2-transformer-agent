"""Plan geometry, intervention isolation, loss and counterfactual checks."""
import unittest
import torch

from .executor import Executor, objective, plans, relative, wrap
from .executor_eval import interventions, stitch, metrics


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(64)
        self.pose = torch.randn(4,121,5).cumsum(1)
        self.path = plans(self.pose)
        self.cases = interventions(self.path,self.path.roll(1,0),45)

    def test_axes_and_wrap(self):
        a = torch.tensor([0.,0.,0.,90.,5.])
        b = torch.tensor([30.,20.,10.,110.,-5.])
        torch.testing.assert_close(relative(a,b),torch.tensor([20.,30.,10.,-20.,10.]))
        self.assertEqual(wrap(-358.),2.)
        torch.testing.assert_close(self.path[:,0,0],relative(self.pose[:,0],self.pose[:,8]))
        torch.testing.assert_close(self.path[:,-1,-1],relative(self.pose[:,56],self.pose[:,120]))

    def test_tail_and_fixed_plan(self):
        for k,name in [(1,'suffix'),(4,'far')]:
            torch.testing.assert_close(self.path[:,:,:k],self.cases[name][:,:,:k],atol=0,rtol=0)
            torch.testing.assert_close(stitch(self.path,self.path,k),self.path,atol=2e-5,rtol=1e-5)
        changed = self.pose.clone()
        changed[:,65:] += 8
        other = interventions(plans(changed),self.path,45)
        torch.testing.assert_close(self.cases['single'],other['single'],atol=0,rtol=0)
        # Replacing a tail with its own continuation in a new world orientation
        # must preserve the turn and forward/right displacements after the join.
        a = torch.zeros_like(self.path)
        b = a.clone()
        a[:,:,1,3] = 90.
        b[:,:,2,0] = 50.
        out = stitch(a,b,2)
        torch.testing.assert_close(out[0,0,2],torch.tensor([0.,50.,0.,90.,0.]))

    def test_only_allowed_inputs(self):
        h = torch.randn(4,512)
        phase = torch.zeros(4,dtype=torch.long)
        for arm,mode in [('near','suffix'),('visual','shuffled'),('plan','wrong_rgb'),('blindbias','wrong_rgb')]:
            model = Executor(arm)
            a = model(h,self.path[:,0],phase)
            b = model(h.roll(1,0) if mode=='wrong_rgb' else h, self.cases[mode][:,0],phase)
            for x,y in zip(a,b):
                torch.testing.assert_close(x,y,rtol=0,atol=0)

    def test_coordinate_controls(self):
        h = torch.randn(4,8,512)
        for arm,rows,cols in [('route',0,slice(3,5)),('hybridbias',1,slice(3,5)),
                              ('turnbias',0,slice(0,3))]:
            net = Executor(arm)
            path = self.path[:,0].clone()
            altered = path.clone()
            altered[:,rows:,cols] += 15
            for x,y in zip(net.segment(h,path), net.segment(h,altered)):
                torch.testing.assert_close(x,y,atol=0,rtol=0)

    def test_planner_only_needs_used_horizon(self):
        h = torch.randn(4,8,512)
        net = Executor('twobias')
        path = self.path[:,0]
        for x,y in zip(net.segment(h,path), net.segment(h,path[:,:4])):
            torch.testing.assert_close(x,y,atol=0,rtol=0)
        for invalid in (path[:,:3],path[...,:4]):
            with self.assertRaises(ValueError):
                net.segment(h,invalid)

    def test_output_shapes_and_gradients(self):
        for arm in ('integral','bias','full'):
            net = Executor(arm)
            y = torch.zeros(4,8,4,11)
            y[0,0,:,2:4] = 3
            out = net.segment(torch.randn(4,8,512),self.path[:,0])
            self.assertEqual(out[0].shape,(4,8,4,2))
            loss = objective(net,out,y)
            loss.backward()
            grad = net.intent[0].weight.grad
            self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum()>0)

    def test_scores(self):
        u = torch.zeros(4,64,4,11)
        row = metrics(self.pose[:,1:65],u,self.pose,self.pose.roll(1,0),u)
        self.assertEqual(float(row['dist'].max()),0.)
        self.assertEqual(float(row['yaw'].max()),0.)
        self.assertGreater(float(row['donor_dist'].mean()),0.)
