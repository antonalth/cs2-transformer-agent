"""Distribution and termination invariants for the small on-policy runner."""

import unittest
from types import SimpleNamespace
import numpy as np

import torch
from torch.distributions import Normal, Categorical, Bernoulli, kl_divergence

from .rl_update import logp, kl, gae, schedule
from .rl_suite import COLUMNS
from .rl_summarize import summarize
from .decoder import Decoder, execute
from .teacher import Chunk


class TestUpdate(unittest.TestCase):
    def test_schedule(self):
        args = SimpleNamespace(starts='ramp')
        self.assertEqual(
            [schedule(args, i)[:2] for i in range(6)],
            [(0, 32), (4, 80), (2, 160), (4, 320), (2, 480), (4, 480)],
        )

    def test_score_excludes_prefix_and_preserves_cutoff(self):
        a = np.zeros((4, len(COLUMNS)))
        a[:, :5] = [[0, 0, 1, 0, 1], [1, 1, 1, 0, 1], [1, 64, 0, 0, 0], [1, 30, 0, 0, 1]]
        r = summarize(a, COLUMNS, 16)
        self.assertEqual(
            [r[k] for k in ('n', 'excluded', 'wins', 'terminal_other', 'truncated', 'unresolved')],
            [3, 1, 1, 1, 1, 2],
        )

    def test_decoding(self):
        torch.manual_seed(234)
        head = Chunk(16)
        h = torch.randn(32, 16)
        xy, a, b, f = head(h)
        greedy = torch.cat((xy.clamp(-30, 30), torch.stack([a.argmax(-1), b.argmax(-1)], -1), f > 0), -1)
        torch.testing.assert_close(head.predict(h), greedy)
        for hold in ('none', 'move', 'all'):
            d = Decoder(hold=hold)
            raw = d.draw(head(h), torch.Generator().manual_seed(7))
            actual = head.predict(h, d, torch.Generator().manual_seed(7))
            torch.testing.assert_close(actual, execute(raw))
            if hold != 'none':
                held = raw[..., 2 : 4 if hold == 'move' else 11]
                torch.testing.assert_close(held, held[:, :1].expand_as(held))
            p = head(h)
            q = tuple(x + torch.randn_like(x) * 0.1 for x in p)
            k = kl(p, q, d.sigma, d.temp, hold)
            torch.testing.assert_close(k[:, 0], kl(p, q, d.sigma, d.temp)[:, 0])
            if hold == 'all':
                delta = ((p[0] - q[0]) / d.sigma).square().sum(-1) / 2.0
                torch.testing.assert_close(k[:, 1:], delta[:, 1:])
                expected = -((raw[..., :2] - p[0]) / d.sigma).square().sum(-1) / 2.0
                torch.testing.assert_close(logp(p, raw, d.sigma, d.temp, hold)[:, 1:], expected[:, 1:])

    def test_distributions(self):
        torch.manual_seed(123)
        sigma, temp = 0.2, 1.3
        p, q = (torch.randn(7, 4, 15).split((2, 3, 3, 7), -1) for _ in range(2))

        def reference(params):
            xy, a, b, buttons = params
            return (
                Normal(xy, sigma),
                Categorical(logits=a / temp),
                Categorical(logits=b / temp),
                Bernoulli(logits=buttons / temp),
            )

        def total(rows):
            return sum(x.sum(-1) if x.ndim == 3 else x for x in rows)

        a, b = reference(p), reference(q)
        parts = [d.sample() for d in a]
        u = torch.cat([v if v.ndim == 3 else v[..., None] for v in parts], -1)
        expected = total([kl_divergence(x, y) for x, y in zip(a, b)])
        torch.testing.assert_close(kl(p, q, sigma, temp), expected)
        ratio = total([x.log_prob(v) - y.log_prob(v) for x, y, v in zip(a, b, parts)])
        torch.testing.assert_close(logp(p, u, sigma, temp) - logp(q, u, sigma, temp), ratio)

    def test_gae(self):
        s = torch.zeros(3, 2, 16)
        s[:, :, 4] = torch.tensor([[3.0, 0.0], [5.0, 1.0], [5.0, 3.0]])
        s[1:, 0, 5] = 1.0
        v = torch.tensor([[1.0, 1.0], [0.0, 3.0], [9.0, 4.0]])
        torch.testing.assert_close(gae(s, v, 1.0, 1.0), torch.tensor([[1.0, 6.0], [0.0, 3.0]]))


if __name__ == '__main__':
    unittest.main()
