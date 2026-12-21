import unittest
import torch

from .dm_temporal import TemporalHead
from .dm_transfer import TickQueue, ScopeHead, client_delay, client_motion


class TransferTests(unittest.TestCase):
    def test_client_mouse_matches_adapter(self):
        x = torch.tensor([[[1.,-1.]]*4]*2)
        out, residual = client_motion(x, torch.zeros(2,2), torch.tensor([False,True]))
        torch.testing.assert_close(out[0].sum(0), torch.tensor([4.004,-4.004]))
        torch.testing.assert_close(out[1], out[0]*(.818933*40/90))
        y, end = client_motion(-x, residual, torch.tensor([False,True]))
        torch.testing.assert_close(y.sum(1)+out.sum(1), torch.zeros(2,2))
        torch.testing.assert_close(end, torch.zeros_like(end))
        d = client_delay(torch.tensor([0., .05, .6, .93, .999]))
        self.assertEqual(d.tolist(), [0,1,2,3,3])

    def test_partial_issued_ticks_never_cross_death(self):
        ticks = torch.tensor([[4,4],[4,2],[4,4],[1,4],[4,3]])
        fresh = torch.tensor([[1,1],[0,0],[0,1],[0,0],[1,0]], dtype=torch.bool)
        for d in range(6):
            idle = torch.zeros(2, 4, 11)
            queue = TickQueue(idle)
            delay = torch.full_like(ticks, d)
            plays = []
            for t, reset in enumerate(fresh):
                plan = (torch.arange(1,5)+4*t).view(1,4,1).expand_as(idle)
                result = queue.push(plan, delay[t], reset)
                plays.append(result[:,:,0].masked_fill(torch.arange(4) >= ticks[t,:,None], 0))
            executed = TickQueue.executed(ticks, fresh, delay)
            for world in range(2):
                count = torch.bincount(torch.stack(plays)[:,world].long().flatten(), minlength=21)
                self.assertEqual(int(count[1:].max()), 1)
                torch.testing.assert_close(count[1:].view(-1,4).sum(1), executed[:,world])

    def test_roundtrip_old_and_new_heads(self):
        head = TemporalHead(16, 8)
        old = head.export()
        old.pop('scope_temp')
        self.assertIsNone(TemporalHead.load(old).scope)
        head.scope = ScopeHead(.45)
        restored = TemporalHead.load(head.export())
        patches = torch.randn(4,300,384)
        score = head.scope(patches)
        torch.testing.assert_close(restored.scope(patches), score)
        flags = head.scope.logits(score, torch.tensor([True,False,True,False]))
        self.assertTrue((flags[1::2] == -15*.45).all())
        self.assertTrue((flags[:,1:] == -15*.45).all())
        flags.sum().backward()
        self.assertTrue(all(x.grad is not None for x in head.scope.parameters()))
