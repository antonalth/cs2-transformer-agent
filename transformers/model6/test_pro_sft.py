"""Regression checks for the optional Model 7 combat stage."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

from .pro_duel_metrics import group_seats
from .pro_sft_pair_report import command_counts,command_ci,death_context
from .squad66 import TeamMemory
from .pro_sft import peak,returns
from .pro_sft_fit import Combat,digest,install,loss
from .pro_sft_eval import SwapDetector,Smooth
from .dm_local import Local


def body():
    return nn.Sequential(nn.Linear(512,256),nn.SiLU(),nn.Linear(256,192),nn.SiLU(),nn.Linear(192,60))


class Supervision(unittest.TestCase):
    def test_combat_lineage_accepts_only_the_shared_counter_alias(self):
        from .pro_ppo import validate_combat_resume
        start=[{'round':0}]
        cursor=[{'round':27556}]
        def identity(counts,sha='original'):
            return dict(combat=dict(parent=dict(step=913,counts=counts,sha256=sha)))
        def check(saved):
            validate_combat_resume(dict(identity=saved,counts=cursor,step=914),identity(start))
        check(identity(start))
        check(identity(cursor))
        with self.assertRaises(ValueError):
            check(identity([dict(cursor[0])]))
        with self.assertRaises(ValueError):
            check(identity(cursor,sha='different'))
        self.assertEqual(start,[{'round':0}])

    def test_combat_ppo_update_and_resume(self):
        from .pro_ppo import Learner,add_combat_group,RATES
        def learner():
            net=nn.Module()
            net.body=body()
            net.image=SimpleNamespace(centers=torch.tensor([[4.,4.],[12.,4.]]),stride=8)
            return Learner(net)
        m=learner()
        opt=m.optimizer()
        x=torch.randn(4,512,requires_grad=True)
        m.net.body(x).mean().backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        old=opt.state_dict()
        def attach(m,opt):
            m.net.combat=Combat(m.net.body,True)
            add_combat_group(m,opt)
        attach(m,opt)
        self.assertEqual(opt.param_groups[-1]['base'],RATES['actor'])
        self.assertEqual(opt.state_dict()['param_groups'][:-1],old['param_groups'])
        grid=torch.randn(4,2,4)
        grid[:,:,0]=torch.tensor([1.,-1.,1.,-1.])[:,None]
        base=m.net.body(x).view(-1,4,15)
        out=m.net.combat(x,grid,m.net.image,base)
        out[:,:,[0,1,13]].sum().backward()
        for t in (m.net.body[-1].weight,m.net.combat.body[-1].weight,
                  m.net.combat.spatial[-1].weight,x):
            self.assertGreater(t.grad.abs().max().item(),0)
        opt.step()
        restored=learner()
        second=restored.optimizer()
        attach(restored,second)
        restored.load_state_dict(m.state_dict(),strict=True)
        second.load_state_dict(opt.state_dict())
        for a,b in zip(m.parameters(),restored.parameters(),strict=True):
            torch.testing.assert_close(a,b)
            torch.testing.assert_close(opt.state.get(a,{}),second.state.get(b,{}))

    @unittest.skipUnless(torch.cuda.is_available(),'requires CUDA pinned offload')
    def test_checkpoint_offload(self):
        from .team_study_net import build
        from .team_study_full import recompute
        from contextlib import nullcontext
        net=build('null_xy_deep',19).cuda()
        n=112
        def features(*size):
            return torch.randn(n,*size,device='cuda',dtype=torch.bfloat16,requires_grad=True)
        wave=features(96,24)
        data=(features(2496),features(128),features(1200,96),wave.transpose(1,2),
              features(1200,4).float(),torch.ones(n,device='cuda',dtype=torch.bool))
        def run(offload):
            context=torch.autograd.graph.save_on_cpu(pin_memory=True) if offload else nullcontext()
            with context,torch.autocast('cuda',dtype=torch.bfloat16):
                pred=recompute(net.act,*data)
            grad=torch.autograd.grad(pred.square().mean(),(wave,net.akv.weight,net.vkv.weight))
            self.assertTrue(all(g.isfinite().all() and g.abs().max()>0 for g in grad))
            return pred.detach(),grad
        torch.testing.assert_close(run(False),run(True),rtol=0,atol=0)

    def test_death_context_resets_per_pov_and_uses_eight_decisions(self):
        t = np.zeros((5,10,19))
        t[...,12] = 4
        t[:,9,11] = 1
        truth = np.zeros((5,10,4,8))
        truth[0,1,1,2] = 1   # eight intervals earlier is out of window
        truth[1,2,1,2] = 1
        truth[2,7,1:3,2] = 1
        truth[3,8,1,2] = 1
        t[3,9,17] = 1
        t[3,8,8] = 25
        t[4,9,8] = 10
        out,counts = death_context(dict(trace=t,truth=truth),5)
        self.assertEqual(len(counts['single']),1)
        self.assertEqual([out[k]['deaths'] for k in ('no_view','single','multiple','dealt')],[3,1,1,1])

    def test_planner_cache_can_allocate_directly_at_rollout_precision(self):
        memory = TeamMemory(width=16,layers=1,heads=2)
        original = memory.cache(3,groups=2)
        small = memory.cache(3,groups=2,dtype=torch.bfloat16)
        self.assertEqual(original.dtype,torch.float32)
        self.assertEqual(small.dtype,torch.bfloat16)
        self.assertEqual(original.shape,small.shape)

    def test_team_camera_bootstrap_keeps_teammates_together(self):
        trace = np.zeros((10,20,19),dtype='f')
        trace[...,7] = 1
        trace[...,12] = 4
        actions = np.random.default_rng(42).normal(size=(10,20,4,11)).astype('f')
        truth = np.zeros((10,20,1,8),dtype='f')
        truth[5:,...,6] = 1
        raw = dict(trace=trace,actions=actions,truth=truth)
        counts = command_counts(raw,5)
        self.assertEqual(counts.shape,(2,62))
        self.assertGreater(counts[0,0],0)
        self.assertTrue((counts[1]==0).all())
        np.testing.assert_array_equal(counts,group_seats(command_counts(raw,1),5))
        reference = np.ones((3,9))
        self.assertEqual(command_ci(counts,counts,reference),
                         dict(boundary_ratio=[0.,0.],command_tv=[0.,0.]))

    def test_smoothing_is_causal_and_does_not_cross_lives(self):
        reset = torch.ones(2,dtype=torch.bool)
        rule = Smooth(nn.Identity(),reset)
        pulse = torch.zeros(2,4,15)
        pulse[:,-1,0] = 4
        pulse[:,:,13] = 1
        first = rule(pulse)
        torch.testing.assert_close(first[0,:,0],torch.tensor([0.,0.,0.,2.]))
        torch.testing.assert_close(first[:,:,2:],pulse[:,:,2:])
        reset[0] = False
        second = rule(torch.zeros_like(pulse))
        torch.testing.assert_close(second[0,:,0],torch.tensor([1.,.5,.25,.125]))
        self.assertEqual(second[1].count_nonzero(),0)

    def test_return_has_finite_horizon_and_stops_at_death(self):
        records = torch.zeros(7,2,6)
        records[4,:,3] = 1
        records[2,1,4] = 1
        records[2,1,1] = 50
        reward = returns(records,horizon=4)
        torch.testing.assert_close(reward[:,0],torch.tensor([0.,.512,.64,.8,1.,0.,0.]))
        torch.testing.assert_close(reward[:,1],torch.tensor([.32,.4,.5,.8,1.,0.,0.]))

    def test_loss_respects_final_tick_and_primary_button(self):
        logits = torch.zeros(2,4,15,requires_grad=True)
        a = torch.zeros(2,4,11)
        a[0,0,9] = 1
        a[0,1:] = 27
        a[1,:,0] = 1
        value = loss(logits,a,torch.tensor([1,4]))
        value.backward()
        self.assertTrue(torch.isfinite(value))
        self.assertEqual(logits.grad[0,1:].count_nonzero(),0)
        self.assertLess(logits.grad[0,0,13],0)
        self.assertTrue((logits.grad[1,:,13]>0).all())
        self.assertTrue((logits.grad[1,:,0]<0).all())
        self.assertEqual(logits.grad[...,8:13].count_nonzero(),0)
        self.assertEqual(logits.grad[...,14].count_nonzero(),0)

    def test_channels_preserve_unselected_controls(self):
        base,combat = torch.zeros(3,4,15),torch.ones(3,4,15)
        point = torch.zeros(3,3)
        point[2,2] = .2
        score = torch.tensor([0.,.01,2.])
        for mode,channels in [('both',[0,1,13]),('trigger',[13]),('mouse',[0,1]),('keys',[0,1,13])]:
            head = Combat(body(),False,mode)
            y = head.mix(base,combat,point,score)
            expected = torch.zeros_like(y)
            expected[1:,:,channels] = 1
            if mode=='keys':
                expected[1,:,2:8] = 1
            torch.testing.assert_close(y,expected)
        self.assertEqual(base.count_nonzero(),0)

    def test_actor_reads_its_own_detections_and_preserves_base(self):
        net = nn.Module()
        net.body = body()
        net.image = SimpleNamespace(centers=torch.tensor([[4.,4.],[12.,4.]]),stride=8)
        x = torch.randn(2,512)
        base = net.body(x).view(2,4,15)
        grid = torch.tensor([[[-1.,0.,0.,0.],[1.,.25,.25,1.]]]*2)
        grid[0,:,0] = 0
        det = peak(net,grid)
        torch.testing.assert_close(det[1],torch.tensor([14.,6.,1.,1.]))
        head = Combat(net.body,True)
        torch.testing.assert_close(base,head.predict(x,det[:,:3]),rtol=0,atol=0)
        nn.init.ones_(head.spatial[-1].weight)
        logits = head(x,grid,net.image,base)
        torch.testing.assert_close(logits[0],base[0])
        torch.testing.assert_close(logits[1,:,:2],head.predict(x,det[:,:3])[1,:,:2])
        self.assertFalse(torch.equal(logits[1],base[1]))
        torch.testing.assert_close(base,net.body(x).view(2,4,15),rtol=0,atol=0)

    def test_checkpoint_roundtrip_and_wrong_parent_rejected(self):
        net = nn.Module()
        net.body = body()
        net.image = SimpleNamespace(centers=torch.zeros(1,2))
        head = Combat(net.body,True)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'D.pt'
            torch.save(dict(parent=3,direct=True,combat=head.state_dict(),body=digest(net.body.state_dict()),
                            digest=digest(head.state_dict())),path)
            with self.assertRaises((AssertionError,ValueError)):
                install(net,path,4)
            install(net,path,3)
            self.assertEqual(digest(net.combat.state_dict()),digest(head.state_dict()))
            self.assertFalse(any(p.requires_grad for p in net.combat.parameters()))

    def test_pooling_matches_legacy_neighborhood_read(self):
        image = Local(pixels=True)
        grid = torch.randn(4,len(image.centers),4)
        grid[0,:,0].fill_(-2)
        grid[0,0,0] = -1
        x = torch.randn(4,512)
        head = Combat(body(),True)
        nn.init.normal_(head.spatial[-1].weight)
        base = head.body(x).view(-1,4,15)
        module = SwapDetector(head,'C_pool',None)
        result = module(x,grid,image,base)
        score,point = image.read(grid)
        torch.testing.assert_close(module.last,torch.cat((point[:,:2],score[:,None]),1))
        torch.testing.assert_close(result,head.mix(base,head.predict(x,point),point,score))
        torch.testing.assert_close(result[0],base[0])
