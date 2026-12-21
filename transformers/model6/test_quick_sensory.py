"""Causality and cache tests for the short sensory ablation."""
import unittest

import torch

from .quick_sensory import Player


class TestPlayer(unittest.TestCase):
    @torch.no_grad()
    def test_isolation_and_temporal_window(self):
        torch.manual_seed(7)
        net = Player().eval()
        x = torch.randn(2,38,13,192)
        fresh = torch.zeros(2,38,dtype=torch.bool)
        fresh[:,0] = True
        fresh[1,17] = True
        live = torch.ones_like(fresh)
        baseline = net(x,fresh,live)
        changed = x.clone()
        changed[:,4] *= -1
        diff = (net(changed,fresh,live)-baseline).abs().amax((-2,-1))
        # Last possible impact from frame 4 is via U[19] on frame 34.
        self.assertEqual(float(diff[:,:4].max()),0.)
        self.assertGreater(float(diff[0,34]),1e-6)
        self.assertEqual(float(diff[0,35:].max()),0.)
        self.assertEqual(float(diff[1,17:].max()),0.)
        cache = net.new_cache(2,torch.float32)
        sequential = torch.stack([net.step(x[:,j],fresh[:,j],cache)
                                  for j in range(38)],1).view_as(baseline)
        torch.testing.assert_close(sequential,baseline,atol=5e-6,rtol=5e-6)
        changed = x.clone()
        changed[0,7,12] += 3.
        after = net(changed,fresh,live)
        torch.testing.assert_close(after[1],baseline[1])
        self.assertGreater(float((after[0,7,:12]-baseline[0,7,:12]).abs().max()),1e-5)
        changed = x.clone()
        changed[:,0,12] += 10.
        torch.testing.assert_close(net(changed,fresh,live),baseline)


if __name__=='__main__':
    unittest.main()
