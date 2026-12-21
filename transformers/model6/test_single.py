"""Model 6.4 streaming, reset, causality and gradient checks."""
import unittest
import torch

from .single import Single, Stream, cuts, intervention, CHANNELS
from .rl_single_fit import distill
from .single_ppo import ratios
from .single_live import SharedNoise, TRAIN


class SingleTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(64)
        self.model = Single('aux')
        self.h = torch.randn(4,40,512)
        self.local = torch.randn(4,40,7)
        self.fresh = torch.zeros(4,40,dtype=torch.bool)
        self.fresh[:,0] = True
        self.fresh[0,[1,7,9,16,39]] = True
        self.fresh[1,[8,11,24]] = True

    def test_stream_matches_reset_packed(self):
        for mode in ('own','zero','shuffle','recent'):
            stream = Stream(self.model,mode)
            rows = [stream(h,x,r)[0] for h,x,r in zip(self.h.unbind(1),self.local.unbind(1),self.fresh.unbind(1))]
            params = self.model(self.h,self.local,self.fresh,mode)[0]
            torch.testing.assert_close(torch.stack(rows,1),params)
            self.assertEqual(params.shape,(4,40,4,sum(CHANNELS)))
        reset,invalid = cuts(self.fresh)
        self.assertEqual(reset[0].tolist(),[True,True,True,False,False])
        self.assertEqual(invalid[0,:9].tolist(),[False]+[True]*7+[False])

    def test_causal_and_clears_previous_life(self):
        p = self.model(self.h,self.local,self.fresh)[0]
        self.h[:,:8].normal_()
        self.h[:,30:].normal_()
        q = self.model(self.h,self.local,self.fresh)[0]
        torch.testing.assert_close(p[:2,8:30],q[:2,8:30])
        self.assertFalse(torch.allclose(p[2:,8:16],q[2:,8:16]))

    def test_prefill(self):
        stream = Stream(self.model,prefix=self.h[:,:24])
        p = stream(self.h[:,24],self.local[:,24],self.fresh[:,30])[0]
        q = self.model(self.h,self.local)[0][:,24]
        torch.testing.assert_close(p,q)

    def test_delivery_and_action_log_probability(self):
        old = torch.randn(4,5,4,15)
        p = old.clone().requires_grad_()
        raw = TRAIN.draw(old.split(CHANNELS,-1))
        valid = torch.arange(4)<torch.tensor([4,3,2,1,0])[None,:,None]
        delta,divergence = ratios(p,old,raw,valid)
        torch.testing.assert_close(delta,torch.zeros_like(delta))
        torch.testing.assert_close(divergence,torch.zeros_like(delta))
        delta.sum().backward()
        self.assertEqual(p.grad.masked_select(~valid[...,None]).count_nonzero().item(),0)
        self.assertEqual(p.grad[:,:,1:,2:8].count_nonzero().item(),0)
        self.assertGreater(p.grad[:,:4,0,:].norm().item(),0.)

    def test_shared_randomness_still_reacts_and_leaves_other_draws_identical(self):
        rng = [torch.Generator().manual_seed(7) for _ in range(2)]
        draw = SharedNoise(TRAIN)
        params = torch.zeros(16,4,15)
        for i in range(5):
            draw.fresh = torch.zeros(16,dtype=torch.bool)
            draw.fresh[0] = i==2
            params[:,:,3] = 100 if i==3 else 0
            p = params.split(CHANNELS,-1)
            u,v = draw(p,rng[0]),TRAIN(p,rng[1])
            torch.testing.assert_close(u[...,4:],v[...,4:])
            torch.testing.assert_close(u[...,:2],v[...,:2])
            if i==0:
                previous = u
                torch.testing.assert_close(u,v)
            if i in (1,2):
                torch.testing.assert_close(u[1:,:,2:4],previous[1:,:,2:4])
            if i==2:
                torch.testing.assert_close(u[0],v[0])
            if i==3:
                self.assertTrue((u[...,2]==1).all())
            if i==4:
                torch.testing.assert_close(u[1:],v[1:])

    def test_one_output_and_policy_gradient(self):
        p = self.model(self.h,self.local,self.fresh)[0]
        distill(p,torch.randn_like(p)).backward()
        # Movement is sampled once per decision. The other three copies
        # are trained by the pro BC objective, not the held-action loss.
        used = torch.ones(4,15,dtype=torch.bool)
        used[1:,2:8] = False
        self.assertTrue(torch.equal(self.model.action.weight.grad.norm(dim=-1).view(4,15)>0,used))
        self.assertGreater(self.model.slow.memory.weight_hh_l0.grad.norm().item(),0.)
        flat = Single('flat')
        torch.testing.assert_close(flat(self.h,self.local)[0],flat(self.h,self.local,mode='zero')[0])
        with self.assertRaises(ValueError):
            intervention(self.h[:1],'shuffle')
