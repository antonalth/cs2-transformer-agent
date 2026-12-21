"""Timing, masking and autoregressive feedback invariants of the matched head benchmark."""
import unittest

import torch

from .action_heads import ARMS, Rollout, categorical, examples, make, objective, targets
from .policy import bins


class ActionHeadsTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(77)
        self.h = torch.randn(5, 64)
        self.actions = torch.randn(5, 4, 11)
        self.actions[..., 2:4] = torch.randint(0, 4, (5, 4, 2))
        self.actions[..., 4:] = (self.actions[..., 4:] > 0).float()
        self.previous, remaining = examples(self.actions, [2, 3])
        self.y, self.live = targets(dict(actions=self.actions, remaining=remaining), torch.arange(5))

    def test_isolation(self):
        self.assertEqual(self.live.sum(1).tolist(), [8, 4, 12, 8, 4])
        self.assertFalse(self.previous[[0, 2]].any())
        torch.testing.assert_close(self.previous[[1, 3, 4]], self.actions[[0, 2, 3], -1])
        torch.testing.assert_close(self.y[:, :4], self.actions)
        torch.testing.assert_close(self.y[2, :12], self.actions[2:].flatten(0, 1))
        self.assertFalse(self.y[~self.live].any())
        torch.testing.assert_close(categorical(self.y)[..., :2], bins(self.y[..., :2]))

    def test_masking_and_gradients(self):
        for arm in ARMS:
            head = make(arm, 64, 64)
            loss = objective(head, self.h, self.previous, self.y, self.live)
            other = self.y.clone()
            other[~self.live] = self.actions[0, 0]
            torch.testing.assert_close(loss, objective(head, self.h, self.previous, other, self.live))
            loss.backward()
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in head.parameters()))

    def test_baseline_equivalence(self):
        head = make('A', 64)
        expected = head.loss(self.h, self.actions[..., :2], self.actions.long(), self.live[:, :4])
        torch.testing.assert_close(objective(head, self.h, self.previous, self.y, self.live), expected)

    @torch.no_grad()
    def test_plan_and_execution(self):
        reset = torch.ones(5, dtype=torch.bool)
        for arm in ARMS:
            head = make(arm, 64, 64)
            actor = Rollout(head, 5, 'cpu')
            scorer = Rollout(head, 5, 'cpu')
            for i in range(5):
                h = self.h.roll(i, 0)
                plan = scorer(h, reset if not i else ~reset, full=True)
                self.assertEqual(plan.size(1), 4 if arm == 'A' else 16)
                torch.testing.assert_close(plan[:, :4], actor(h, reset if not i else ~reset))

    def test_sampling(self):
        actor = Rollout(make('D', 64, 64), 5, 'cpu', 8, True)
        def replay():
            torch.manual_seed(17)
            return torch.stack([actor(self.h, torch.full((5,), i == 0)) for i in range(4)])
        out = replay()
        torch.testing.assert_close(out, replay())
        self.assertFalse(out[:2].any())
        self.assertTrue(out[2:].any())

    @torch.no_grad()
    def test_causality(self):
        for arm in ('C', 'D'):
            head = make(arm, 64, 64)
            before = self.y.clone() if arm == 'C' else categorical(self.y)
            context = head.context(self.h)
            pred = head.hidden(context, before)
            before[:, 4:] = before[:, 4:].roll(1, 0)
            torch.testing.assert_close(pred[:, :4], head.hidden(context, before)[:, :4])
            h = head.generate(self.h, before[:, 0], before[:, :0])
            self.assertEqual(h.shape, (5, 16, 11))
            torch.testing.assert_close(h[:, :4], head.generate(self.h, before[:, 0], before[:, :0], length=4))

    @torch.no_grad()
    def test_feedback_and_resets(self):
        reset = torch.ones(5, dtype=torch.bool)
        for arm in ARMS:
            head = make(arm, 64, 64)
            runner = Rollout(head, 5, 'cpu')
            start = runner(self.h, reset)
            self.assertEqual(start.shape, (5, 4, 11))
            self.assertEqual(start.dtype, torch.float32)
            self.assertTrue(start.is_contiguous())
            if arm in ('C', 'D'):
                expected = start if arm == 'C' else categorical(start)
                torch.testing.assert_close(runner.last, expected[:, -1])
            runner(self.h*2, ~reset)
            partial = runner(self.h, torch.arange(5)%2 == 0)
            torch.testing.assert_close(partial[::2], start[::2])
            torch.testing.assert_close(runner(self.h, reset), start)

    @torch.no_grad()
    def test_commitment(self):
        runner = Rollout(make('D', 64, 64), 5, 'cpu', 8)
        reset = torch.ones(5, dtype=torch.bool)
        idle = runner(self.h, reset)
        self.assertFalse(idle.any())
        prefix = runner.prefix.clone()
        runner(self.h, ~reset)
        torch.testing.assert_close(runner.prefix[:, :4], prefix[:, 4:])
        self.assertFalse(runner(self.h, reset).any())
