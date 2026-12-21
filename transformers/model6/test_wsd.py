"""Regression tests for the four-rank training and evaluation path."""
import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

from .teacher import Chunk
from .wsd import atomic_save, inherit, milestones
from .wsd_data import FRAMES, HOUR, MAPS, MAX_CLIPS, Pack, WORLD, identity, layout, schedule
from .wsd_eval import select
from .wsd_step import denominators


class WsdTests(unittest.TestCase):
    def test_next_pass(self):
        spec = dict(mode='full', steps=110, frames=50000, seed=61, index='same',
                    schedule='first', peak=.0006, warmup=1500, wd=.05)
        first = dict(spec=spec, steps=110, branch=None)
        second = dict(spec, steps=112, schedule='second', seed=62)
        inherit(second, 'full01', first)
        self.assertEqual(second['prior_steps'], 110)
        self.assertEqual(second['prior_frames'], 50000)
        third = dict(spec, steps=108, schedule='third', seed=63)
        inherit(third, 'full02', dict(spec=second, steps=112, branch=None))
        self.assertEqual(third['prior_steps'], 222)
        self.assertEqual(third['prior_frames'], 100000)
        self.assertEqual(third['dev_seed'], 61)
        for invalid in [dict(first, steps=109), dict(first, branch={})]:
            with self.assertRaises(ValueError):
                inherit(second.copy(), 'full01', invalid)
        for change in (dict(index='changed'), dict(frames=123), dict(peak=.01), dict(seed=61),
                       dict(schedule='first'), dict(wd=0.), dict(mode='sweep')):
            with self.assertRaises(ValueError):
                inherit(dict(second, **change), 'full01', first)

    def test_schedule(self):
        lengths = [1]*17 + [479, 480, 481, 959, 960]
        rows = [dict(split=s, map=m, sha=f'{m}_{i}', frames=sum(lengths),
                     spans=[(j*FRAMES, 0, n) for j, n in enumerate(lengths)])
                for m in MAPS for i, s in enumerate(('train', 'train', 'dev', 'test'))]
        lanes, frames = schedule(rows, 61)
        self.assertEqual(len(lanes), WORLD)
        self.assertEqual({len(lane) for lane in lanes}, {len(frames)})
        self.assertEqual(frames[-1], 2*len(MAPS)*sum(lengths))
        self.assertTrue((np.diff(frames) > 0).all())
        self.assertEqual(identity(lanes), identity(schedule(rows, 61)[0]))
        self.assertNotEqual(identity(lanes), identity(schedule(rows, 62)[0]))
        actual = []
        for lane in lanes:
            for p in lane:
                ends = layout(p)
                self.assertEqual(len(ends), MAX_CLIPS+2)
                self.assertEqual(ends[-1], FRAMES)
                self.assertEqual(ends[len(p.samples)], p.frames)
                self.assertTrue((np.diff(ends) >= 0).all())
                actual.extend((d['sha'], span) for d, span in p.samples)
        expected = [(d['sha'], span) for d in rows if d['split'] == 'train' for span in d['spans']]
        self.assertCountEqual(actual, expected)

    def test_distributed_loss(self):
        # A rank with no frames and two different ambiguous movement denominators.
        torch.manual_seed(61)
        head = Chunk(16)
        h = torch.randn(4, 5, 16, requires_grad=True)
        a = torch.randn(4, 5, 4, 11)
        a[..., 2:4] = torch.randint(0, 4, a[..., 2:4].shape)
        a[..., 4:] = (a[..., 4:] > 0).float()
        lengths = [0, 1, 3, 5]
        live = (torch.arange(5)[None, :] < torch.tensor(lengths)[:, None])[:, :, None].expand(-1,-1,4)
        counts = denominators([((None, None, v), Pack('', [], n))
                               for v, n in zip(a, lengths)], False)
        ref = head.loss(h, a[..., :2], a.long(), live)
        parts = [WORLD*head.loss(x, y[..., :2], y.long(), m, counts=counts)
                 for x, y, m in zip(h, a, live)]
        merged = torch.stack(parts).mean()
        torch.testing.assert_close(merged, ref)
        params = [h, *head.parameters()]
        for x, y in zip(torch.autograd.grad(merged, params), torch.autograd.grad(ref, params)):
            torch.testing.assert_close(x, y)

    def test_milestones(self):
        plan = milestones(np.arange(1, 5316)*HOUR, True)
        self.assertEqual([d.end for d in plan], [250, 500, 1000, 2500, 5315])
        last = 0
        for d in plan:
            self.assertGreater(d.fork, last)
            self.assertLess(d.fork, d.end)
            self.assertAlmostEqual(d.rate(.0003, d.fork), .0003)
            self.assertAlmostEqual(d.rate(.0003, d.end), .000003)
            last = d.end

    def test_save(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'latest.pt'
            for step in (2, 4):
                atomic_save(path, dict(steps=step, rng=torch.get_rng_state()))
                self.assertEqual(torch.load(path, weights_only=True)['steps'], step)
                self.assertFalse(path.with_suffix('.partial').exists())

    def test_sweep(self):
        rows = [dict(trial=i, manifest='a', schedule='b', loss=v)
                for i, v in enumerate([2.5, 2.4, 2.4, 2.6])]
        self.assertEqual(select(rows[::-1])['trial'], 1)
        for invalid in [rows[:-1], [*rows[:3], rows[2]], [*rows[:3], dict(rows[3], loss=np.nan)],
                        [*rows[:3], dict(rows[3], schedule='c')]]:
            with self.assertRaises(ValueError):
                select(invalid)
