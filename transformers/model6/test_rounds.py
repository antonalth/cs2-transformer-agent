"""Small CPU invariants for the persistent PPO runner."""
import unittest
import numpy as np
import torch

from .rl_pairs import scores
from .round_policy import advantages, checkpoint_path, loss_weights, temporal_modules
from .student_model import Student


class RoundTests(unittest.TestCase):
    def test_paired_results(self):
        baseline = np.zeros((4, 8))
        baseline[:, 2] = [1, 0, -1, 1]
        tested = baseline.copy()
        tested[:, 2] = [-1, 1, 1, 1]
        result = scores(tested, dict(idle=baseline))
        self.assertEqual((result['idle']['gained'], result['idle']['lost']), (2, 1))
        tested[1, 6] = 3
        with self.assertRaises(AssertionError):
            scores(tested, dict(idle=baseline))

    def test_checkpoint_names(self):
        self.assertEqual(checkpoint_path('mix').name, 'mix.pt')
        self.assertEqual(checkpoint_path('a/100000').name, '100000.pt')
        for invalid in ('/a', 'a/../x', '../0', 'a/0.pt'):
            with self.assertRaises(ValueError):
                checkpoint_path(invalid)

    def test_terminal_and_bootstrap(self):
        rewards = torch.tensor([[0., 0.], [1., 0.], [-1., 1.]])
        ends = torch.tensor([[False, False], [True, False], [True, False]])
        values = torch.zeros(4, 2)
        values[-1] = torch.tensor([20., 2.])
        # Slot zero has a terminal followed immediately by a different round.
        result = advantages(rewards, ends, values, gamma=.5, lam=1.)
        torch.testing.assert_close(result, torch.tensor([[.5, .5], [1., 1.], [-1., 2.]]))

    def test_inactive_seat_still_receives_team_return(self):
        active = torch.tensor([[True], [False], [False]])
        ends = torch.tensor([[False], [False], [True]])
        result = advantages(ends.float(), ends, torch.zeros(4, 1), gamma=.5, lam=1.)
        weight = loss_weights(active, torch.tensor([3]))
        torch.testing.assert_close(weight * result, torch.tensor([[.25], [0.], [0.]]))

    def test_equal_groups(self):
        active = torch.tensor([[True, True, True, False], [True, True, False, False]])
        weight = loss_weights(active, torch.tensor([0, 0, 2, 2]))
        torch.testing.assert_close(weight.sum(0), torch.tensor([.25, .25, .5, 0.]))
        torch.testing.assert_close(loss_weights(~torch.ones_like(active), torch.arange(4)),
                                   torch.zeros_like(weight))

    def test_temporal_update_does_not_change_any_kv(self):
        net = Student(1).eval().requires_grad_(False)
        tail = temporal_modules(net).requires_grad_(True)
        x = torch.randn(2, 1, 300, 384)
        flow = torch.randn(2, 1, net.c.motion_dim)

        @torch.no_grad()
        def step():
            cache = net.new_cache(2)
            result = net.features(x, flow, cache)[0]
            return result, cache[0]

        before, cache = step()
        with torch.no_grad():
            for p in tail.parameters():
                p.add_(.01)
        after, updated = step()
        self.assertFalse(torch.allclose(before, after))
        torch.testing.assert_close(cache, updated, atol=0., rtol=0.)
