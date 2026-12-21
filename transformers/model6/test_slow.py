import unittest

import torch

from .executor import plans
from .slow import ARMS, Slow, as_path, targets, encode, decode, tokens
from .slow_live import Planner
from .slow_joint import Joint, JOINT


class SlowTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(62)
        self.h = torch.randn(4,64,512)
        self.pose = torch.randn(4,121,5).cumsum(1)

    def test_exact_executor_contract(self):
        y = targets(self.pose,64)
        self.assertEqual(y.shape,(4,8,14))
        expected = plans(self.pose)[:,:,:4].clone()
        expected[:,:,1:,3:] = 0.
        torch.testing.assert_close(as_path(y),expected)
        torch.testing.assert_close(decode(encode(y)),y)

    def test_no_future_feature(self):
        alt = self.h.clone()
        alt[:,17:] = 0
        torch.testing.assert_close(tokens(self.h)[:,:3],tokens(alt)[:,:3],atol=0,rtol=0)
        self.assertFalse(tokens(self.h)[:,0,512:].any())

    @torch.no_grad()
    def test_prefill_matches_full_and_uses_no_future(self):
        for arm in ARMS:
            model = Slow(arm).eval()
            model.vocab.normal_(0,.25)
            expect = model.predict(tokens(self.h))[0]
            for offset in (0,32):
                stream = Planner(model,self.h[:,:offset] if offset else None)
                buf = torch.empty(4,512)
                for i in range(offset,64):
                    step = stream(buf.copy_(self.h[:,i]))
                    torch.testing.assert_close(step,as_path(expect[:,i//8]),atol=2e-4,rtol=2e-5)
                self.assertEqual(len(stream.generated),(64-offset)//8)

    def test_loss_gradients(self):
        for arm in ARMS:
            net = Slow(arm)
            y = encode(targets(self.pose,64))
            cls = torch.zeros(y.shape[:2],dtype=torch.long)
            loss = net.loss(tokens(self.h),y,cls)
            loss.backward()
            g = net.embedding[1].weight.grad
            self.assertTrue(torch.isfinite(g).all() and g.abs().sum()>0)

    def test_joint_channels_and_gradients(self):
        x = tokens(self.h)
        route = encode(targets(self.pose,64))
        for arm in JOINT:
            model = Joint(arm).eval()
            z,r = model.predict(x)[0].split((64,14),-1)
            self.assertEqual(bool(z.any()),arm not in ('joint','plain'))
            self.assertEqual(bool(r.any()),arm in ('joint','both','turn'))
            labels = torch.zeros(4,64,4,11)
            loss,_,_ = model.objective(x,self.h,labels,route)
            loss.backward()
            if arm not in ('local','plain'):
                self.assertTrue(model.slow.memory.weight_ih_l0.grad.abs().sum()>0)
            grad = model.probe.weight.grad
            self.assertEqual(grad is not None and bool(grad.any()),arm not in ('latent','plain'))
            if arm=='aux':
                # The route can shape the gradient, never the deployed packet.
                self.assertTrue(model.probe.weight.grad.abs().sum()>0)
                self.assertFalse(model.project.weight.grad[:,64:].any())

    @torch.no_grad()
    def test_counterfactual_messages(self):
        model = Joint('both').eval()
        original = Planner(model)(self.h[:,0])
        for mode,cols in [('latent_only',slice(0,64)),('route_only',slice(64,78))]:
            swapped = Planner(model,swap=mode)(self.h[:,0])
            expected = original.clone()
            expected[:,cols] = original.roll(2,0)[:,cols]
            torch.testing.assert_close(swapped,expected)

    @torch.no_grad()
    def test_executor_can_consume_each_message_online(self):
        for arm in JOINT:
            model = Joint(arm).eval()
            stream = Planner(model)
            expected = model.predict(tokens(self.h))[0]
            for i,h in enumerate(self.h.unbind(1)):
                msg = stream(h)
                torch.testing.assert_close(msg,expected[:,i//8],atol=2e-5,rtol=2e-5)
                self.assertEqual(model.execute(h,msg,torch.tensor(i%8))[0].shape,(4,4,2))
