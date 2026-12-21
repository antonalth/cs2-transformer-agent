"""Mixer integration on real geometry, exact replay ticks and native snapshots."""

import unittest
from types import SimpleNamespace
import numpy as np

from .sound_events import Scene, Source, Live, Strides, geometry, team_slots, utility
from .sound_map import unpack
from .sound_cues import clock_steps, enhance
from .sound_recorded import preceding


class SoundTests(unittest.TestCase):
    def test_wrapped_listener_and_subtick(self):
        np.testing.assert_array_equal(team_slots(10,8,5)[0],[8,9,5,6,7])
        np.testing.assert_array_equal(team_slots(10,3,5)[0],[3,4,0,1,2])
        mix=Live(ambient=False)
        p=np.zeros((30,16),'f')
        p[:10,6:11]=(3,100,0,4,30)
        mix.step(p,[10,8,0,1])
        x=np.zeros((4,582),'f')
        a=x[:,:480].reshape(4,30,16)
        a[:]=p
        a[1:,5,10]-=1
        a[2:,7,7]=0
        # Simulation ended after tick 3. Empty padding cannot kill other seats.
        a[3]=0
        sounds=mix._ticks(p,4,team_slots(10,8,5)[1],None,x)
        self.assertEqual([(s.kind,s.owner,s.offset) for s in sounds],
                         [('shot',2,375),('death',4,750)])
        self.assertEqual(mix._ticks(p,4,{},None,np.zeros_like(x)),[])

    def test_clock_matches_live(self):
        ticks=np.arange(128)
        speed=np.full(128,240.)
        speed[44:72]=0
        speed[72:]=160
        truth=clock_steps(ticks,speed,speed>=0,speed<0)
        np.testing.assert_array_equal(truth,[18,38,90,116])
        mix=Live(ambient=False)
        p=np.zeros((30,16),'f')
        p[:10,6:11]=(2,100,0,4,30)
        mix.step(p,[10,0,0,1])
        results=[]
        for i in range(0,len(ticks),4):
            x=np.zeros((4,582),'f')
            a=x[:,:480].reshape(4,30,16)
            a[:]=p
            a[:,0,0]+=np.cumsum(speed[i:i+4])/64
            for s in mix._ticks(p,i+4,{0:0},None,x):
                self.assertEqual(s.kind,'step')
                results.append(i+s.offset//375)
            p=a[-1]
        np.testing.assert_array_equal(results,truth)

    def test_cancelled_reload_and_zoom(self):
        import pandas as pd
        t=np.arange(200)
        df=pd.DataFrame(dict(steamid=7,tick=t,health=100,duck_amount=0.,is_airborne=False,
                             X=0.,Y=0.,Z=0.,is_in_reload=(t>=10)&(t<70),
                             active_weapon_name=np.where(t<90,'AK-47','AWP'),
                             is_scoped=(t>=100)&(t<150),m_zoomLevel=1+(t>=110)))
        parser=SimpleNamespace(parse_ticks=lambda _:df.copy())
        table=enhance(parser,{10:[Source('reload',7)],150:[Source('scope_marker',7)]})
        self.assertEqual(sorted((k,s.kind) for k,v in table.items() for s in v),
                         [(32,'clipout'),(90,'draw'),(100,'zoom'),(110,'zoom'),(150,'unzoom')])

    def test_recorded_clip_has_no_lookahead(self):
        pcm=np.zeros((10000,2),np.int16)
        pcm[5513,0]=32000
        x=preceding(pcm,4)
        self.assertFalse(x[:3].any())
        self.assertTrue(x[3,0].any())
        self.assertFalse(x[:,1].any())
        self.assertFalse(preceding(pcm,1).any())

    def test_surface_and_sight(self):
        geo = geometry("de_dust2")
        # Cross one actual large floor triangle within acoustic range.
        tri = geo.tris[
            np.argmax(
                geo.tris[:, 15] * (np.abs(geo.tris[:, 14]) > 0.9) * (geo.tris[:, 3].view("<u4") == 0)
            )
        ]
        middle = tri[:3] + (tri[4:7] + tri[8:11]) / 3
        above = middle + np.array([0, 0, 64])
        surf, block = geo.trace([[*above, 90, 0]], [middle - (0, 0, 64), above + (2, 0, 0)])
        self.assertEqual(block.shape, (1, 2))
        self.assertGreater(block[0, 0], 0)
        self.assertEqual(block[0, 1], 0)
        self.assertEqual(len(surf), 2)
        self.assertGreater(len(geo.names), 10)

    def test_no_future_or_inactive_audio(self):
        demo = SimpleNamespace(
            sha="test",
            map="de_dust2",
            ids=np.tile(np.arange(10), (5, 1)),
            tick=np.arange(100, 120, 4),
            state=np.zeros((5, 107), "f"),
        )
        actors = demo.state[:, :90].reshape(5, 10, 9)
        actors[:, :, 6:8] = (2, 100)
        actors[3:, 1, 7] = 0
        hud = np.zeros((5, 10, 8))
        clip = (0, 5, 5, [0, 1], 8)
        scene = Scene("de_dust2", ambient=False)
        events = {107: [Source("shot", 0, 4)]}
        a = scene.replay(demo, clip, hud, events)
        self.assertEqual(a.shape, (8, 2, 1500))
        self.assertFalse(a[:2].any())
        self.assertFalse(a[2, :, :1125].any())
        self.assertTrue(a[2, :, 1125:].any())
        self.assertFalse(a[5:7].any())
        b = scene.replay(demo, clip, hud, {**events, 112: [Source("shot", 0, 6)]})
        np.testing.assert_array_equal(a[:4], b[:4])
        self.assertTrue((a[4] != b[4]).any())
        self.assertFalse(scene.replay(demo, clip, hud, {}).any())

    def test_state_layout(self):
        with self.assertRaises(ValueError):
            unpack(np.zeros((10, 20), dtype=np.uint8))

    def test_world_events(self):
        a = np.zeros((17, 6), "f")
        b = a.copy()
        a[0, 3] = 1
        b[8, 3:5] = [3, 20]
        b[12, 3:5] = [4, 10]
        b[16, 3:5] = [1, 40]
        self.assertEqual([s.kind for s in utility(a, b, 13)], ["he", "smoke", "molotov", "plant"])
        self.assertEqual(list(utility(b, b, 14)), [])
        c = b.copy()
        c[16, 5] = 1
        self.assertEqual([s.kind for s in utility(b, c, 15)], ["defuse"])
        c[16, 4] = 0
        self.assertEqual([s.kind for s in utility(b, c, 16)], ["bomb"])

    def test_reset_and_weapon(self):
        mix = Live(ambient=False)
        players = np.zeros((30, 16), "f")
        players[:10, 6:11] = (2, 100, 0, 8, 20)
        self.assertFalse(mix.step(players, [10, 0, 0, 3]).any())
        players[0, 10] -= 1
        self.assertTrue(mix.step(players, [10, 0, 4, 3])[0].any())
        players[0, 11] += 1
        out = mix.step(players, [10, 0, 8, 3])
        self.assertFalse(out[0].any())
        self.assertTrue(out[1].any())
        self.assertFalse(mix.step(players, [10, 0, 0, 4]).any())

    def test_grounded_steps_only(self):
        stride = Strides(4)
        players = np.zeros((4, 9), "f")
        players[:, 7] = 100
        players[1, 8] = 1
        players[2, 5] = 1
        changed = np.zeros(4, bool)
        for k in range(5):
            moved = players.copy()
            moved[:, 0] += [15, 15, 15, 40]
            due = stride.advance(players, moved, changed)
            np.testing.assert_array_equal(due, [] if k < 4 else [0])
            players = moved


if __name__ == "__main__":
    unittest.main()
