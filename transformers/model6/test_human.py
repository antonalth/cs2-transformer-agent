"""Loss and data-boundary tests for the solo human-prior comparison."""
import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

from .dm_joint import human_kl
from .rl_dm_human import MotionPrior, windows


class HumanTests(unittest.TestCase):
    def test_mask_and_held_control(self):
        ref = torch.zeros(3,4,15)
        valid = torch.tensor([[True]*4, [True,False,False,False], [False]*4])
        params = torch.zeros_like(ref)
        params[0,1:,2:8] = torch.arange(6)
        params[1,1:] = 45.
        params[2] = 45.
        params[..., -1] = -3.
        params[0,0,0] = 2.
        params.requires_grad_()
        loss = human_kl(params, ref, valid, 'move')
        self.assertAlmostEqual(float(loss.detach()), .4, places=5)
        loss.backward()
        expected = torch.zeros_like(params)
        expected[0,0,0] = .4
        torch.testing.assert_close(params.grad, expected, rtol=0., atol=1e-7)
        self.assertEqual(torch.count_nonzero(params.grad[~valid]), 0)
        self.assertEqual(human_kl(params, ref, ~torch.ones_like(valid), 'none'), 0.)

    def test_lives_angles_and_scales(self):
        p = np.zeros((961,2,5),'f')
        p[0,:,3] = 179
        p[1:,:,3] = -179
        u = np.zeros((960,2,3),'f')
        u[0,0,2] = 1
        live = np.ones((960,2),bool)
        live[4,1] = False
        scales = list(windows(p,u,live))
        t, lane, ctx, feat = scales[0]
        self.assertAlmostEqual(float(feat[0,7+9]), .2)
        self.assertEqual(ctx[0]-ctx[1],1)
        self.assertFalse(np.any((t==7)&(lane==1)))
        self.assertEqual(scales[-1][1].tolist(), [0])
        self.assertEqual(scales[-1][0].tolist(), [959])
        self.assertEqual(len(scales[0][0]), 479)

    def test_resume_and_pre_update_scoring(self):
        p = np.zeros((32,2,5),'f')
        p[:,1,0] = np.arange(32)*8
        u = np.zeros((32,2,4),'f')
        r = np.zeros((32,2,6),'f')
        r[...,5] = 4
        raw = dict(positions=p, signals=u, records=r)
        with tempfile.TemporaryDirectory() as tmp:
            bank = Path(tmp)/'demo.npz'
            examples = list(windows(p,u[:-1,...,1:],r[:-1,:,5]==4))
            ctx = np.concatenate([w[2] for w in examples])
            x = np.concatenate([w[3] for w in examples])
            np.savez(bank,context=ctx.repeat(8),features=x.repeat(8,axis=0))
            d = MotionPrior(125,bank)
            bonus, note = d.step(raw)
            self.assertTrue((bonus==0).all())
            self.assertEqual(note['matched'],[14,8,0,0,0])
            dest = Path(tmp)/'state.pt'
            torch.save(d.state(),dest)
            resumed = MotionPrior(999,bank)
            resumed.restore(torch.load(dest,weights_only=True))
            a, info = d.step(raw)
            b, other = resumed.step(raw)
            self.assertEqual(info,other)
            np.testing.assert_array_equal(a,b)
            self.assertTrue((a[0::4]==0).all())
