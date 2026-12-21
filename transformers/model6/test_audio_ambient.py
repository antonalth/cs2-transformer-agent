"""Verify optional map beds against a privately prepared stereo bank."""

import os
from pathlib import Path
import unittest

import numpy as np

from .audio_ambient import Ambient, TRACKS, SAMPLES


ROOT = Path(os.environ.get("AUDIO_BANK", "/work/audio")) / "ambient"


@unittest.skipUnless((ROOT / "index.json").exists(), "no private map beds")
class Ambience(unittest.TestCase):
    def test_seven_stereo_beds_normalized_with_contiguous_wrap(self):
        self.assertEqual(len(TRACKS), 7)
        for name in TRACKS:
            with self.subTest(name=name):
                bed = Ambient(ROOT, name, 5)
                clean = bed.bed[:, : bed.period]
                self.assertAlmostEqual(np.mean(clean**2), 1.0, places=4)
                self.assertGreater(np.std(clean[0] - clean[1]), 0.01)
                self.assertEqual(len(set(bed.phase)), 5)
                bed.phase[0] = bed.period - 10
                y = np.zeros((5, 2, SAMPLES), np.float32)
                self.assertIs(bed.add(y), y)
                np.testing.assert_array_equal(y[0, :, :10], clean[:, -10:] * bed.gain)
                np.testing.assert_array_equal(y[0, :, 10:], clean[:, : SAMPLES - 10] * bed.gain)
                self.assertEqual(bed.phase[0], SAMPLES - 10)

    def test_life_boundaries_seed_and_gain(self):
        bed = Ambient(ROOT, "de_dust2", 3, db=-59, seed=2)

        def chunk(*args):
            return bed.add(np.zeros((3, 2, SAMPLES), np.float32), *args)

        first = chunk()
        second = chunk([0, 1, 1], [0, 1, 0])
        self.assertFalse(second[0].any())
        np.testing.assert_array_equal(first[1], second[1])
        self.assertFalse(np.array_equal(first[2], second[2]))
        bed.reset()
        np.testing.assert_array_equal(first, chunk())
        louder = Ambient(ROOT, "de_dust2", 3, db=-39, seed=2)
        np.testing.assert_allclose(louder.add(np.zeros_like(first)), first * 10, rtol=2e-7)


if __name__ == "__main__":
    unittest.main()
