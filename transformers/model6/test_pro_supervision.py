import unittest
from types import SimpleNamespace
import torch

from .pro_supervision import attach,points,spatial,action_loss
from .squad69 import spatial_loss
from .dm_local import grid
from .squad69_optim import groups
from .team_study_net import build
from .squad69_long import imitation


class ProTests(unittest.TestCase):
    def test_heads(self):
        net=build('null_xy_deep',70619)
        attach(net)
        gs=groups(net)
        params={id(p):g for g in gs for p in g['params']}
        self.assertEqual(len(params),sum(p.requires_grad for p in net.parameters()))
        self.assertEqual(len(params),sum(len(g['params']) for g in gs))
        for name in ('detect.weight','body.4.weight','ally.weight','v7.aux.2.weight',
                     'trunk.ids','v7.clock','empty','audio.stem.0.weight'):
            self.assertFalse(params[id(net.get_parameter(name))]['muon'])
        self.assertTrue(params[id(net.body[0].weight)]['muon'])
        for layer in (net.vkv,net.akv):
            self.assertEqual(params[id(layer.weight)]['split'],(96,96))

    def test_targets(self):
        image=SimpleNamespace(stride=8,centers=grid(8))
        truth=torch.zeros(3,10,4)
        truth[0,0]=torch.tensor([4.,4.,512.,1])
        truth[0,1]=torch.tensor([316.,236.,768.,0])
        truth[1,0]=torch.tensor([319.5,.5,1000,1])
        truth[1,1]=torch.tensor([315.,5.,500.,1])
        foe,point=points(image,truth,True)
        friend,_=points(image,truth,False)
        self.assertEqual(foe.nonzero().tolist(),[[0,0],[1,39]])
        self.assertEqual(friend.nonzero().tolist(),[[0,1199]])
        self.assertTrue((point[0,0]==0).all())
        self.assertAlmostEqual(float(point[1,39,0]),-.125)
        out=torch.randn(3,1200,4,requires_grad=True)
        for enemy in (True,False):
            pick=truth.clone()
            pick[...,2].masked_fill_(pick[...,3]!=int(enemy),0.)
            loss=spatial(image,out,truth,enemy)
            torch.testing.assert_close(loss,spatial_loss(image,out,pick))
            loss.backward()
        self.assertTrue(torch.isfinite(out.grad).all())

    def test_human_mask_and_weight(self):
        p=torch.randn(5,8,4,15,requires_grad=True)
        action=torch.zeros(5,8,4,11)
        valid=torch.ones(5,8,dtype=torch.bool)
        valid[1,2:]=False
        idx=torch.where(valid.flatten())[0]
        truth=torch.zeros(len(idx),10,4)
        base=imitation(p,action,valid[...,None].expand(-1,-1,4))[0]
        torch.testing.assert_close(action_loss(p,action,valid,idx,truth),base)
        truth[-1,0]=torch.tensor([4,4,512,1])
        focused=action_loss(p,action,valid,idx,truth)
        single=imitation(p[-1:,-1:],action[-1:,-1:],torch.ones(1,1,4,dtype=torch.bool))[0]
        torch.testing.assert_close(focused,(base*len(idx)+.5*single)/(len(idx)+.5))
        focused.backward()
        self.assertEqual(p.grad[~valid].abs().sum(),0)


class PPOTests(unittest.TestCase):
    def test_solo_slots(self):
        from .pro_ppo import Memory
        mem=Memory(2,8,'cpu')
        for x in mem.data:
            x[0].zero_()
            x[1].fill_(4)
        trace=torch.zeros(1,8,19)
        trace[...,12]=4
        trace[:,5,12]=0
        trace[:,0,17]=trace[:,6,17]=1
        rgb,_,_,fresh,idx,_,live,reset=mem.inputs(1,trace)
        self.assertEqual(idx.tolist(),[0,1,2,3,4,6,7])
        self.assertTrue((rgb==4).all())
        self.assertEqual(fresh.tolist(),[True,False,False,False,False,True,False])
        self.assertTrue(reset[1:].all())
        self.assertFalse(live[1:].any())

    def test_likelihood(self):
        from .pro_ppo import action_logits,TRAIN,CHANNELS,ratios
        x=torch.randn(1,8,4,15)
        p=action_logits(x)
        torch.testing.assert_close(p[...,:2],x[...,:2])
        torch.testing.assert_close(p[...,2:8],2*x[...,2:8])
        torch.testing.assert_close(p[...,8:],x[...,8:])
        raw=TRAIN.draw(p.split(CHANNELS,-1))
        actual=torch.ones(1,8,4,dtype=torch.bool)
        actual[:,6,2:]=False
        actual[:,7]=False
        q=p.clone()
        q[~actual]=5.
        q[:,:,1:,2:8]=4.  # movement is held, only first tick sampled
        delta,kl=ratios(q,p,raw,actual)
        torch.testing.assert_close(delta,torch.zeros_like(delta))
        torch.testing.assert_close(kl,torch.zeros_like(kl))

    def test_handoff(self):
        from .pro_ppo import choose,BUDGET
        counts=[{k:0 for k in g} for g in BUDGET]
        self.assertEqual(choose(counts),(0,'ffa'))
        counts[0]['ffa']=20_000_000
        self.assertEqual(choose(counts),(1,'tdm'))
        counts[1]['tdm']=10_000_000
        self.assertEqual(choose(counts),(2,'round'))
        counts[2]['round']=5
        self.assertEqual(choose(counts),(2,'tdm'))
        self.assertIsNone(choose(BUDGET))
