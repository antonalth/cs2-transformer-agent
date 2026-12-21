"""CPU mixer tests. Optional integration cases read the private AUDIO_BANK directory."""

from dataclasses import replace
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .audio_mixer import Bank, EFFECTS, Event, Mixer, RATE, SAMPLES, SHOTS


ROOT = Path(os.environ.get("AUDIO_BANK", "/work/audio"))
ORIGIN = (0, 0, 0)
STEP = Event("step", ORIGIN)


def fixture(path):
    """Make deterministic synthetic stereo samples with two delayed ears."""
    pcm = np.zeros((3, 192 + 8 * SAMPLES), np.float32)
    pcm[0, 96:-96] = np.random.default_rng(42).uniform(-0.1, 0.1, 8 * SAMPLES)
    pcm[1] = pcm[0] * 0.5
    pcm[2] = pcm[:2].mean(axis=0)
    np.save(path / "pcm.npy", pcm)
    h = np.zeros((19, 72, 2, 96), np.float32)
    h[:, :, 0, 3] = 1
    h[:, :, 1, 14] = 1
    np.save(path / "hrtf.npy", h)
    row = dict(
        clips=[[96, 8 * SAMPLES]],
        delay=0,
        distance=[[0, 1], [1000, 0]],
        volume=1,
        occlusion=1,
        children=[],
    )
    doc = dict(
        rate=RATE,
        surfaces={},
        events={"ct_concrete.stepleft": row, "player.death": dict(row, delay=2 * SAMPLES + 1)},
    )
    (path / "index.json").write_text(json.dumps(doc))
    return Bank(path)


class Streaming(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.mix = Mixer(fixture(Path(tmp.name)), seats=2, volume=0.5)
        self.eyes = np.zeros((2, 4))

    def test_room_and_equalization_history(self):
        dry=self.mix.render(self.eyes,[STEP])
        self.mix.reset()
        eq=np.zeros(64,'f')
        eq[12]=1.
        y=self.mix.render(self.eyes,[STEP],room=[1,1],eq=eq)
        np.testing.assert_array_equal(y[:,:,:12],0.)
        np.testing.assert_allclose(y[:,:,12:390],dry[:,:,:378],atol=1.e-6)
        self.assertTrue((y[:,:,500:]!=dry[:,:,488:-12]).any())
        tail=self.mix.render(self.eyes,room=[1,1],eq=eq,fresh=[1,0])
        np.testing.assert_array_equal(tail[0],0.)
        self.assertTrue(tail[1].any())
        self.mix.reset()
        self.assertFalse(self.mix.render(self.eyes,room=[1,1],eq=eq).any())

    def test_self_and_binaural_firs(self):
        out = self.mix.render(self.eyes, [replace(STEP, owner=0)])
        self.assertEqual(out.shape, (2, 2, 1500))
        self.assertEqual(out.dtype, np.float32)
        x = self.mix.bank.pcm[:, 96 : 96 + SAMPLES]
        np.testing.assert_array_equal(out[0], x[:2] * 0.5)
        for ch, delay in enumerate([3, 14]):
            np.testing.assert_array_equal(out[1, ch, :delay], 0.0)
            np.testing.assert_array_equal(out[1, ch, delay:], x[2, :-delay])

    def test_cross_tick_offsets_and_delays(self):
        a = self.mix.render(self.eyes, [STEP])
        self.mix.reset()
        b = self.mix.render(self.eyes, [replace(STEP, offset=SAMPLES - 1)])
        np.testing.assert_array_equal(b, 0.0)
        np.testing.assert_array_equal(self.mix.render(self.eyes)[:, :, :-1], a[:, :, 1:])
        self.mix.reset()
        for events in ([Event("death", ORIGIN, owner=0)], []):
            np.testing.assert_array_equal(self.mix.render(self.eyes, events), 0.0)
        delayed = self.mix.render(self.eyes)
        np.testing.assert_array_equal(delayed[:, :, 0], 0.0)
        self.assertTrue(delayed.any())

    def test_overlapping_sources_and_listener_reset(self):
        left = replace(STEP, xyz=(0, 300, 0))
        right = replace(STEP, xyz=(0, -300, 0), offset=375)
        separate = []
        for ev in (left, right):
            self.mix.reset()
            separate.append(self.mix.render(self.eyes, [ev]))
        self.mix.reset()
        np.testing.assert_allclose(
            self.mix.render(self.eyes, [left, right]), sum(separate), atol=1.0e-6
        )
        tail = self.mix.render(self.eyes, fresh=[1, 0])
        np.testing.assert_array_equal(tail[0], 0.0)
        self.assertTrue(tail[1].any())
        self.eyes[1, 0] = np.nan
        out = self.mix.render(self.eyes, live=[1, 0])
        np.testing.assert_array_equal(out, 0.0)
        self.eyes[1, 0] = 0
        np.testing.assert_array_equal(self.mix.render(self.eyes), 0.0)

    def test_attenuation_and_wall_filter(self):
        def energy(x, wall=0.0):
            self.mix.reset()
            y = self.mix.render(self.eyes, [replace(STEP, xyz=(x, 0, 0))], np.full((2, 1), wall))
            return np.linalg.norm(y), np.linalg.norm(np.diff(y, axis=-1)) / np.linalg.norm(y)

        near, hi = energy(200)
        distant, _ = energy(850)
        occluded, low = energy(200, 1)
        self.assertLess(distant, near)
        self.assertLess(occluded, near)
        self.assertLess(low, hi)

    def test_refuse_invalid_inputs(self):
        for ev in (
            replace(STEP, offset=1500),
            replace(STEP, owner=2),
            replace(STEP, gain=-1),
            replace(STEP, xyz=(0, 0, np.nan)),
            replace(STEP, kind="unknown"),
        ):
            with self.assertRaises(ValueError):
                self.mix.render(self.eyes, [ev])
        with self.assertRaises(ValueError):
            self.mix.render(self.eyes, [STEP], occlusion=np.zeros((1, 1)))


@unittest.skipUnless((ROOT / "index.json").exists(), "no private audio bank")
class LocalBank(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = Bank(ROOT)
        cls.eyes = np.zeros((1, 5))

    def test_weapons_surfaces_variations(self):
        for wid, name in SHOTS.items():
            self.assertEqual(self.bank.name(Event("shot", ORIGIN, weapon=wid)), name)
            self.assertTrue(self.bank.rows[name]["clips"])
        for name in EFFECTS.values():
            self.assertTrue(self.bank.rows[name]["clips"])
        self.assertEqual(
            self.bank.name(Event("shot", ORIGIN, weapon="M4A1-S")), "weapon_m4a1.silenced"
        )
        self.assertEqual(
            self.bank.name(Event("shot", ORIGIN, weapon=8, silenced=False)), "weapon_m4a1.single"
        )
        self.assertEqual(self.bank.name(replace(STEP, team=2, surface="wood")), "t_wood.stepleft")
        self.assertEqual(self.bank.name(replace(STEP, surface="grate")), "ct_metalgrate.stepleft")
        self.assertEqual(self.bank.name(replace(STEP, surface="unknown")), "ct_concrete.stepleft")
        mixer = Mixer(self.bank, seats=1)
        a = mixer.render(self.eyes, [STEP])
        mixer.reset()
        b = mixer.render(self.eyes, [replace(STEP, variant=1)])
        self.assertTrue(np.any(a != b))

    def test_direction_timing_and_spectrum(self):
        mixer = Mixer(self.bank, seats=1)

        def play(kind, xyz, yaw=0):
            mixer.reset()
            return mixer.render([[0, 0, 0, yaw]], [Event(kind, xyz)])[0]

        for kind in ("shot", "step"):
            for sign in (-1, 1):
                y = play(kind, (0, sign * 300, 0))
                lead = np.correlate(*y, mode="full").argmax() - (SAMPLES - 1)
                self.assertLess(sign * lead, 0)
                self.assertGreater(sign * (np.linalg.norm(y[0]) - np.linalg.norm(y[1])), 0.0)
                np.testing.assert_allclose(play(kind, (300, 0, 0), -90 * sign), y, atol=1.0e-5)
        front = play("shot", (300, 0, 0))
        for xyz in ((-300, 0, 0), (0, 0, 300), (0, 0, -300)):
            self.assertGreater(np.linalg.norm(play("shot", xyz) - front), 0.05)

    def test_fast_tail_preserves_first_quarter_second(self):
        a, b = (Mixer(self.bank, 1, fast_tails=flag) for flag in (False, True))
        for k in range(12):
            events = [Event("shot", (0, 300, 0))] if not k else []
            x, y = (mix.render(self.eyes, events) for mix in (a, b))
            if k < 4:
                np.testing.assert_array_equal(x, y)
            self.assertTrue(np.isfinite(y).all())
        self.assertTrue(y.any())


if __name__ == "__main__":
    unittest.main()
