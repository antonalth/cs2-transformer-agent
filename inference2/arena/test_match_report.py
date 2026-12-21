"""Verify score attribution independently of the Steam client."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from match_report import report


class MatchReportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root/'policy.log').write_text('Policy ready example/1 server control\nMatch finished 45\n')
        self.server = self.root/'server.log'
        self.lines = """[Arena] Acquired slot 0
[Arena] Released native bot K=3 D=1 damage=300
[Arena] Match 45 start 123 0
[Arena] Acquired slot 0
[Arena] Loadout weapon_ak47=1 weapon_awp=37
[Arena] Released native bot K=2 D=1 damage=165 plans=151 applied=596 idle=8 scoped=96
[Arena] Acquired slot 0
[Arena] Loadout weapon_ssg08=13
[Arena] Released native bot K=1 D=0 damage=100 plans=52 applied=208 idle=0 scoped=16
[Arena] Match 45 round 600123 38400
[Arena] Acquired slot 0
[Arena] Released native bot K=4 D=1 damage=400
"""

    def test_controlled_intervals_only(self):
        self.server.write_text(self.lines)
        score = report(self.root)
        self.assertEqual(score['kd'], 3)
        self.assertEqual(score['elapsed_s'], 600)
        self.assertEqual(score['totals']['scoped'], 112)
        self.assertEqual(score['totals']['damage'], 265)
        self.assertEqual(score['by_main_item']['weapon_awp']['K'], 2)

    def test_reject_short_missing_or_wrong_match(self):
        for end in ('[Arena] Match 45 round 501000 32000', '', '[Arena] Match 46 round 600123 38400'):
            self.server.write_text(self.lines.split('[Arena] Match 45 round')[0]+end)
            with self.assertRaises(ValueError):
                report(self.root)

    def test_client_roster_and_ack_time(self):
        log = self.lines.replace('Acquired slot 0','Acquired slot 0 physical client').replace(
            'Released native bot','Released player').replace('[Arena] Match 45 round',
            '[Arena] Player summary roster=24 full=600 samples=600 scoreboardKills=3 place=8 leader=9\n'
            '[Arena] Match 45 round')
        self.server.write_text(log)
        score = report(self.root)
        self.assertEqual(score['client'], 'player')
        self.assertEqual(score['active_s'], (596+208)/64)
        self.assertEqual(score['roster']['place'], 8)
        for bad in (log.replace('roster=24', 'roster=23'), log.replace('full=600','full=599')):
            self.server.write_text(bad)
            with self.assertRaises(ValueError):
                report(self.root)


if __name__ == '__main__':
    unittest.main()
