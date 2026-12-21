"""Safety checks for the matched-context sampler and the holdout boundary."""
from collections import Counter
import unittest

import numpy as np
import torch

from .seven import CONTEXTS, FRAMES, lanes, reshape, schedule, streaming_order
from .seven_index import partition, segments
from .seven_prepare import MAPS


class SevenTests(unittest.TestCase):
    def test_exact_coverage(self):
        ticks = np.arange(1008)*4
        ticks[1000:] += 8
        rounds = np.arange(1008) >= 1002
        ids = np.ones((1008, 2), int)
        ids[1004:, 1] = 2
        valid = np.ones((1008, 2, 2), bool)
        valid[994:996, 0, 1] = False
        spans = segments(ticks, rounds, ids, valid)
        seen = np.zeros_like(ids)
        self.assertIn((0, 0, 960), spans)
        self.assertIn((960, 0, 34), spans)
        for start, slot, length in spans:
            end = start+length
            self.assertLessEqual(length, 960)
            self.assertTrue((np.diff(ticks[start:end]) == 4).all())
            self.assertTrue((ids[start:end] == ids[start]).all())
            self.assertTrue((rounds[start:end] == rounds[start]).all())
            seen[start:end, slot] += 1
        np.testing.assert_array_equal(seen, valid.all(-1))

    def test_transitive_split(self):
        rows = [dict(series=s, groups=g, official=o) for s, g, o in [
            ('1', ['ab'], 'train'), ('1', ['cd'], ''), ('2', ['cd', 'ef'], ''),
            ('3', ['ef'], 'val'), ('4', ['ff'], ''), ('5', ['11'], ''), ('6', ['22'], 'test')]]
        partition(rows, {'ff': 'quarantine', '11': 'train'})
        self.assertEqual([r['split'] for r in rows], ['dev']*4 + ['test', 'train', 'test'])

    def test_shared_schedule(self):
        rows = [dict(map=m, split=s, sha=f'{i*3+j:08x}', spans=[(k*960, 0, 960) for k in range(5)])
                for i, m in enumerate(MAPS) for j, s in enumerate(('train', 'dev', 'test'))]
        inv = [dict(map=r['map'], sha256=r['sha']) for r in rows]
        for n in (0, 1, 2, 3, 4):
            train, dev = schedule(rows, 61, n, 1, False)
            self.assertEqual(len(train), len(MAPS)*(n or 5))
            self.assertEqual(len(dev), len(MAPS))
            self.assertTrue(all(r['split'] == 'train' for r, _ in train))
            self.assertTrue(all(r['split'] == 'dev' for r, _ in dev))
            reordered = lanes(streaming_order(train, inv))
            self.assertEqual(len(set(map(len, reordered))), 1)
            self.assertEqual(Counter((r['sha'], s) for r, s in train),
                             Counter((r['sha'], s) for lane in reordered for r, s in lane if s))

    def test_reshaping_preserves_data(self):
        n = FRAMES*2
        x = torch.arange(n, dtype=torch.float32)
        data = (x[:, None, None].expand(n, 300, 384), x[:, None].expand(n, 440),
                x[:, None, None].expand(n, 4, 11), (x % 960 < 481)[:, None].expand(n, 4))
        for seconds in CONTEXTS:
            batch = reshape(data, seconds*16)
            for original, value in zip(data, batch.values(), strict=True):
                self.assertEqual(value.size(1), seconds*16)
                self.assertEqual(value.data_ptr(), original.data_ptr())
                torch.testing.assert_close(original.reshape(n, -1)[:, 0], value.reshape(n, -1)[:, 0])


if __name__ == '__main__':
    unittest.main()
