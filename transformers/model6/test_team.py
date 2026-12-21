"""Recurrent inference parity, density accounting, and reward boundaries."""
from dataclasses import replace
import ctypes as ct
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from .student_model import Student
from .rl_density import lives, spawn_stats
from .rl_dm_report import aggregate, compare
from .dm_curriculum import Schedule, LEVELS, FRAMES, EpisodeStats
from .rl_team_report import exploration
from .team_env import contacts, TEAM_BUILD, DM_BUILD
from .team_policy import sequence_mask
from .team_rewards import Rewards, Visits, deathmatch_reward, CELLS, BANDS, SIZE


class TeamTests(unittest.TestCase):
    def test_only_first_eligible_pause_in_each_zone_and_life(self):
        from .rl_dm_habits import first_pause
        rec = np.zeros((6, 2, 6), dtype='f')
        rec[3, 0, 4] = 1
        row = dict(t=np.array([0, 1, 1, 2, 2, 4, 4, 5]), lane=np.array([0, 0, 1, 0, 1, 0, 1, 1]))
        zone = np.array([3, 3, 3, 4, 3, 3, 3, 4])
        first = first_pause(dict(records=rec), row, zone, row['t'] > 0)
        np.testing.assert_array_equal(np.flatnonzero(first), [1, 2, 3, 5, 7])

    def test_matched_views_hold_location_weights_constant(self):
        from .rl_dm_confirm import matched_views
        ref = dict(support=np.full((2, 2), 50), mass=np.zeros((2, 2, 1, 1)))
        ref['mass'][:, 0] = 1.
        def case(first):
            return dict(quiet=np.ones(64, dtype=bool), hold=np.arange(64) >= 32,
                        zone=(np.arange(64)%32 >= first).astype(int),
                        yaw=np.zeros(64, dtype=int), pitch=np.zeros(64, dtype=int))
        out = matched_views([case(8), case(24)], ref)
        for result in out.values():
            self.assertEqual((result['baseline'], result['candidate']), (.5, .5))
            self.assertEqual(result['reference_fraction'], 1.)

    def test_camera_path_penalty_across_decisions_but_never_lives(self):
        from .dm_joint import camera_excess
        from .rl_dm_ppo import parse_args
        self.assertEqual(parse_args(['joint', '--joint']).camera_prior, 0.)
        row = dict(valid=torch.ones(8, 4, dtype=torch.bool), fresh=torch.arange(8) == 0)
        p = torch.zeros(8, 4, 15, requires_grad=True)
        camera_excess(row, p).backward()
        self.assertTrue(torch.isfinite(p.grad).all())
        with torch.no_grad():
            p[:4, :, 0] = .2
            p[4:, :, 0] = -.2
        loss = camera_excess(row, p)
        self.assertGreater(float(loss.detach()), .25)
        loss.backward()
        self.assertGreater(float(p.grad[3, :, 0].mean()), 0.)
        self.assertFalse(p.grad[..., 2:].any())
        row['fresh'][4] = True
        self.assertAlmostEqual(float(camera_excess(row, p.detach())), 0., places=5)
        row['fresh'][4] = False
        row['valid'][3, 3] = False
        self.assertAlmostEqual(float(camera_excess(row, p.detach())), 0., places=5)

    def test_habit_placement_requires_a_recent_walk_and_ignores_respawn(self):
        from .rl_dm_habits import rewards, ZONES
        rec = np.zeros((41, 2, 6), dtype='f')
        rec[..., 5] = 4
        rec[14, 1, 4] = 1
        pos = np.zeros((41, 2, 5), dtype='f')
        pos[:, :, 0] = np.minimum(np.arange(41), 14)[:, None]*10
        raw = dict(records=rec, positions=pos, camera=np.zeros((41, 2, 4, 2)),
                   signals=np.zeros((41, 2, 4)))
        ref = dict(support=np.full((2, ZONES), 50), occupancy=np.full(ZONES, 100),
                   affinity=np.ones((2, ZONES, 1, 4), dtype='f'), excess=np.ones((12, 2)),
                   burst=np.zeros((8, 32)))
        with patch('model6.rl_dm_habits.reference', return_value=ref) as load:
            parts = rewards(raw, np.zeros(rec.shape[:2], dtype=bool))
        load.assert_called_once_with('train')
        self.assertTrue(np.isfinite(parts).all())
        self.assertGreater(float(parts[23, 0, 1]), 0.)
        self.assertEqual(parts[23, 1, 1], 0.)
        np.testing.assert_array_equal(parts[39, :, 1], 0.)
        self.assertGreater(float(parts[11, 1, 1]), 0.)
        np.testing.assert_array_equal(parts[14:22, 1], 0.)

    def test_optional_steering_bias_is_replayable_and_life_local(self):
        from .dm_joint import RecordedDraw
        from .decoder import Decoder
        from .dm_steering import Steering, SteeredDecoder
        draw = RecordedDraw(Decoder(temp=0.))
        rgb = torch.zeros(2, 1)
        decoder = SteeredDecoder(Steering(damping=.25, continuity=2.), draw, rgb, 0.)
        xy = torch.full((2, 4, 2), .1)
        logits = torch.zeros(2, 4, 3)
        flags = torch.ones(2, 4, 7)
        params = xy, logits, logits, flags
        output = decoder(params, None, torch.ones(2, dtype=torch.bool), None)
        torch.testing.assert_close(draw.sample[..., :2], xy)
        self.assertLess(float(output[..., 0].mean()), .05)
        decoder(params, None, torch.tensor([True, False]), None)
        torch.testing.assert_close(draw.params[:, 0, -2], torch.tensor([.2, 2.2]))
        torch.testing.assert_close(flags, torch.ones_like(flags))

    def test_navigation_damping_uses_only_the_visual_gate(self):
        from .decoder import Decoder
        from .dm_steering import Steering, SteeredDecoder
        decoder = SteeredDecoder(Steering(glide=.2), Decoder(temp=0.), torch.zeros(3, 1), 0.)
        xy = torch.full((3, 4, 2), .1)
        xy[2] = 0.
        logits = torch.zeros(3, 4, 3)
        output = decoder((xy, logits, logits, torch.ones(3, 4, 7)), None,
                         torch.ones(3, dtype=torch.bool), torch.tensor([0., 1., 1.]))
        torch.testing.assert_close(output[0, :, :2], xy[0]/3.)
        torch.testing.assert_close(output[1:, :, :2], xy[1:])

    def test_style_splits_lives_and_excludes_partial_steps(self):
        from .rl_dm_style import trace
        rec = np.zeros((25, 2, 6), dtype='f')
        rec[..., 5] = 4
        rec[8, 0, 4], rec[15, 1, 5] = 1, 2
        pos = np.zeros((25, 2, 5), dtype='f')
        pos[:, :, 0] = np.arange(25)[:, None]*10
        pos[9:, 0, 0] += 1500
        row = trace(dict(records=rec, camera=np.zeros((25, 2, 4, 2)),
                         positions=pos, signals=np.zeros((25, 2, 4))))
        np.testing.assert_array_equal(row['t'][row['lane'] == 0], [7, 19, 23])
        np.testing.assert_array_equal(row['t'][row['lane'] == 1], [7, 11, 23])
        np.testing.assert_allclose(row['distance'], 80)

    def test_style_reward_prefers_missing_human_patterns_at_same_turn_size(self):
        from .rl_dm_style import ratio
        counts = np.array([[8, 2], [3, 5], [0, 0]])
        human = np.array([[2, 8], [3, 5], [1, 1000]])
        values = ratio(counts, human)
        self.assertTrue(np.all(np.abs(values) <= 1))
        self.assertLess(values[0, 0], 0.)
        self.assertGreater(values[0, 1], 0.)
        np.testing.assert_array_equal(values[1], 0.)
        np.testing.assert_array_equal(ratio(counts, counts), 0.)

    def test_style_reward_is_opt_in(self):
        from .rl_dm_ppo import parse_args
        self.assertEqual(parse_args(['same']).style_weight, 0.)
        self.assertEqual(parse_args(['style', '--style-weight', '.05']).style_weight, .05)

    def test_joint_optimizer_continuation_keeps_moments_and_checks_step(self):
        from .rl_dm_ppo import restore_optimizer
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'trial'
            root.mkdir()
            weight = torch.nn.Parameter(torch.ones(2))
            opt = torch.optim.AdamW([dict(name='actions', params=[weight])], lr=.001)
            weight.sum().backward()
            opt.step()
            torch.save(opt.state_dict(), root/'optimizer.pt')
            meta = dict(step=1, args=dict(name='trial'))
            torch.save(dict(joint_ppo=meta), root/'1.pt')
            (root/'train.jsonl').write_text('{"step":1,"updates":1}\n')
            next_opt = torch.optim.AdamW([dict(name='actions', params=[weight])], lr=.0001)
            self.assertEqual(restore_optimizer(next_opt, root/'1.pt'), (1, 1))
            self.assertEqual(next_opt.param_groups[0]['lr'], .0001)
            for key in ('exp_avg', 'exp_avg_sq', 'step'):
                torch.testing.assert_close(next_opt.state[weight][key], opt.state[weight][key])
            meta.update(total_rollouts=4, optimizer_steps=1)
            torch.save(dict(joint_ppo=meta), root/'1.pt')
            self.assertEqual(restore_optimizer(next_opt, root/'1.pt'), (1, 4))
            meta.update(optimizer_steps=2)
            torch.save(dict(joint_ppo=meta), root/'1.pt')
            with self.assertRaisesRegex(ValueError, 'different steps'):
                restore_optimizer(next_opt, root/'1.pt')

    def test_joint_ppo_defaults_leave_temporal_experiments_intact(self):
        from .rl_dm_ppo import parse_args
        old = parse_args(['temporal'])
        self.assertEqual((old.worlds, old.batch, old.epochs, old.lr, old.noise), (48, 8, 4, .0015, 1.))
        new = parse_args(['joint', '--joint', '--lr', '.00021'])
        self.assertEqual((new.worlds, new.batch, new.epochs, new.lr, new.noise), (24, 4, 2, .00021, .35))

    def test_joint_ppo_optimizer_only_excludes_the_image_encoder(self):
        from types import SimpleNamespace
        from .dm_joint import JointPolicy
        from .dm_local import Local
        from .dm_temporal import TemporalHead
        from .rl_dm_ppo import parse_args
        model = torch.nn.Module()
        model.encoder = torch.nn.Linear(8, 8)
        model.net = torch.nn.Module()
        model.net.block = torch.nn.Linear(8, 8)
        model.net.chunk = torch.nn.Linear(8, 60)
        model.requires_grad_(False)
        local = Local(pixels=True).requires_grad_(False)
        actor = SimpleNamespace(model=model, head=local, calibration=None, threshold=0.,
                                logit_scale=1., preference=None)
        temporal = TemporalHead(8, 24)
        policy = JointPolicy(actor, temporal)
        groups = policy.groups(parse_args(['joint', '--joint']))
        trained = [p for group in groups for p in group['params']]
        expected = [p for layer in (model.net, local, temporal) for p in layer.parameters()]
        self.assertEqual(len(trained), len(set(trained)))
        self.assertEqual(set(trained), set(expected))
        self.assertTrue(all(p.requires_grad for p in trained))
        self.assertFalse(any(p.requires_grad for p in model.encoder.parameters()))
        self.assertFalse(local.training)

    def test_joint_ppo_packs_every_respawn(self):
        from .dm_joint import boundaries
        cuts, position = boundaries(torch.tensor([True, False, True, True, False]))
        self.assertEqual(cuts.tolist(), [0, 8, 12, 20])
        self.assertEqual(position.tolist(), [[0, 1, 0, 0, 1]])

    def test_joint_ppo_replays_calibration_including_life_boundaries(self):
        from .dm_local import Calibration
        torch.manual_seed(349)
        decoder = Calibration(torch.randn(1, Calibration.width))
        controls = tuple(torch.randn(2, 4, d) for d in (2, 3, 3, 7))
        points = torch.tensor([[158., 121., .2], [169., 114., .7]])
        for t in range(5):
            reset = torch.tensor([t in (0, 3), t == 0])
            score = torch.tensor([.1, float(t != 2)])
            old = torch.zeros(2) if decoder.age is None else decoder.age.clone()
            old[reset | (score <= 0.)] = 0.
            live = decoder(controls, points, score, reset, 0.)
            replay = decoder.apply(controls, points, old)
            for x, y in zip(live, replay):
                torch.testing.assert_close(x, y)
        self.assertEqual(decoder.age.tolist(), [2/16, 3/16])

    def test_joint_ppo_does_not_count_held_or_unexecuted_draws(self):
        from .decoder import Decoder
        from .dm_joint import joint_ratio, RecordedDraw
        decoder = Decoder(.35, .7, 'move')
        draw = RecordedDraw(decoder)
        params = torch.zeros(2, 4, 15)
        draw(params.split((2, 3, 3, 7), -1), torch.Generator().manual_seed(7))
        mean = torch.zeros(2, 8)
        row = dict(params=draw.params, raw=draw.sample, renew=torch.tensor([True, False]),
                   mean=mean, sample=mean+1, valid=torch.arange(4)[None] < torch.tensor([[2], [4]]))
        other = params.clone()
        other[0, 2:] = 5.
        other[:, 1:, 2:8] = 4.
        new = mean.clone()
        new[1] = 1.
        ratio, distance = joint_ratio(row, other, new, decoder, .35)
        torch.testing.assert_close(ratio, torch.zeros(2))
        torch.testing.assert_close(distance, torch.zeros(2))
        new[0, 0] = .2
        other[1, 2, 0] = .1
        ratio, distance = joint_ratio(row, other.requires_grad_(), new.requires_grad_(), decoder, .35)
        torch.testing.assert_close(distance, torch.tensor([.04, .01])/(2*.35**2))
        ratio.sum().backward()
        self.assertFalse(other.grad[0, 2:].any())
        self.assertFalse(other.grad[:, 1:, 2:8].any())
        self.assertTrue(other.grad[1, 2, 0].abs() > 0)
        self.assertFalse(new.grad[1].any())
        self.assertTrue(new.grad[0].any())

    def test_usage_window_resets_on_death_and_excludes_expired_contacts(self):
        from .rl_dm_behavior import branch_usage
        rec = np.zeros((10, 2, 6))
        confidence = np.zeros((10, 2))
        confidence[0, 0] = 1.
        rec[0, 0, 3:5] = 1.
        rec[0, 1, 0] = 1.
        rec[1, 0, 4] = 1.
        rec[8, 1, 4] = 1.
        rec[9, 0, [0, 4]] = 1.
        usage = branch_usage(rec, confidence, 0.)
        self.assertEqual(usage['local_decision_pct'], 5.)
        self.assertEqual(usage['local_at_kill_pct'], 100.)
        self.assertEqual(usage['deaths_no_recent_contact_or_local_pct'], 50.)
        self.assertEqual(usage['deaths_recent_contact_without_local_pct'], 25.)
        self.assertIsNone(branch_usage(rec*0, confidence, 1.)['local_at_kill_pct'])

    def test_scoring_periods_keep_same_final_winner(self):
        from .rl_dm_behavior import live_standings
        from .rl_dm_score import scoring_periods
        kills = np.array([[[1, 2, 0]], [[0, 0, 0]], [[0, 0, 1]], [[0, 0, 2]]])
        snapshots = []
        parts = scoring_periods(kills, np.array([[True, False, False]]), snapshots=snapshots)
        np.testing.assert_array_equal(parts[:, 0, 0], [1, 0, 0, 0])
        np.testing.assert_array_equal(parts[:, 0, 1], [1, 0, .5, 1])
        np.testing.assert_array_equal(parts[:, 0, 2], [0, 0, 1, 2])
        rows = live_standings(snapshots)
        self.assertEqual([x['mean_gap'] for x in rows], [1, 1, 1, 2])
        self.assertEqual([x['mean_rank'] for x in rows], [2, 2, 2.5, 3])
        self.assertEqual([x['first'] for x in rows], [0, 0, 0, 0])

    def test_pool_excludes_duplicate_seeds_and_mixed_candidates(self):
        from .rl_dm_pool import pool
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            for name, gain, seed in (('one', 1., 17), ('two', 1., 17), ('three', .7, 18)):
                batch = root/name
                batch.mkdir()
                cfg = dict(solo=True, duration=60, camera_trace=True, seeds=[seed], gain=gain)
                (batch/'run.json').write_text(json.dumps(cfg))
                for item in ['score.json', f'{seed}.json', f'{seed}.npz']:
                    (batch/item).touch()
            with self.assertRaisesRegex(ValueError, 'overlapping'):
                pool(root, 'merged', ['one','two'])
            with self.assertRaisesRegex(ValueError, 'mix'):
                pool(root, 'merged', ['one','three'])
            self.assertFalse((root/'merged').exists())

    def test_history_probe_preserves_live_policy_and_samples_actual_renewals(self):
        from types import SimpleNamespace
        from .dm_temporal import TemporalHead, TemporalDecoder
        torch.manual_seed(450)
        head = TemporalHead(4, 8)
        torch.nn.init.normal_(head.actor.weight, 0, .1)
        decoder = TemporalDecoder(SimpleNamespace(rgb=torch.zeros(2, 1)), None, head, probe=True)
        h, x = torch.randn(960, 2, 4), torch.randn(960, 2, head.context)
        renew = torch.arange(960)[:, None].expand(-1, 2) % 4 == 0
        with torch.no_grad():
            mu = head(h, x)[0]
            decoder.rows = list(zip(h, x, mu, renew))
            result = decoder.probe_history()
            self.assertEqual(result['samples'], 12)
            self.assertGreater(result['rms_difference'][1], .001)
            self.assertLess(result['rms_difference'][256], .0001)
            self.assertIsNone(decoder.state)

    def test_match_credit_survives_respawn_and_stops_at_the_clock(self):
        from .rl_dm_ppo import gae
        reward = np.zeros((5, 2, 2), dtype=np.float32)
        death = np.zeros((5, 2), dtype=np.float32)
        reward[4] = 1
        death[2, 1] = 1
        value = np.zeros_like(reward)
        adv = gae(reward, death, value)
        np.testing.assert_array_equal(adv[-1], 1)
        self.assertEqual(adv[0, 1, 0], 0.)
        self.assertGreater(adv[0, 0, 0], 0.)
        np.testing.assert_array_equal(adv[:, 1, 1], adv[:, 0, 1])
        self.assertAlmostEqual(adv[0, 1, 1], (.999*.998)**4, places=5)
        value[0] = 200
        np.testing.assert_array_equal(gae(reward, death, value)[-1], 1.)

    def test_rank_reward_telescopes_and_excludes_shared_wins(self):
        from .rl_dm_ppo import rank_change
        events = np.zeros((3, 2, 3), dtype=np.uint8)
        events[0, :, 1] = 1
        events[1, :, 0] = 2
        events[2, 0, 2] = 1
        events[2, 1, 2] = 31
        score = np.array([[1, 1], [0, 0], [1, 0]])
        change, wins = rank_change(events, np.array([0, 0]), score)
        np.testing.assert_allclose(change.sum(0), [.5, .25])
        np.testing.assert_array_equal(wins, [True, False])

    def test_temporal_online_replay_holds_and_new_lives(self):
        from types import SimpleNamespace
        from .decoder import Decoder
        from .dm_steering import Steering, SteeredDecoder
        from .dm_temporal import TemporalHead, TemporalDecoder
        from .rl_dm_ppo import likelihood_ratio
        torch.manual_seed(907)
        rgb = torch.zeros(2, 3, 3, 3, dtype=torch.uint8)
        actor = SimpleNamespace(rgb=rgb, threshold=0., point=torch.tensor([[160.,120.,0.]]*2),
                                hidden=torch.randn(2, 8))
        steer = SteeredDecoder(Steering(), Decoder(temp=0.), rgb, 0.)
        net = TemporalHead(8, 24)
        torch.nn.init.normal_(net.actor.weight, 0, .04)
        temporal = TemporalDecoder(actor, steer, net)
        controls = tuple(torch.randn(2, 4, d) for d in (2,3,3,7))
        temporal.reset_match(torch.Generator().manual_seed(7))
        for t in range(6):
            fresh = torch.tensor([t == 0, t in (0, 3)])
            temporal(controls, None, fresh, torch.tensor([1., float(t >= 2)]))
        h, x, means, values, sample, renew = temporal.trajectory()
        self.assertEqual(renew[:, 0].tolist(), [True, False, False, False, True, False])
        self.assertEqual(renew[:, 1].tolist(), [True, False, True, True, False, False])
        self.assertFalse(x[3, 1, -11:].any())
        self.assertEqual(x.shape[-1], TemporalHead.context)
        rerun, predicted, _ = TemporalHead.load(net.export())(h, x)
        torch.testing.assert_close(rerun, means)
        torch.testing.assert_close(predicted, values)
        torch.testing.assert_close(likelihood_ratio(rerun, means, sample), torch.zeros_like(renew).float())
        temporal.reset_match()
        self.assertIsNone(temporal.state)
        self.assertFalse(temporal.previous.any())

    def test_temporal_noise_scale_matches_normal_log_ratio(self):
        from .rl_dm_ppo import likelihood_ratio
        mean = torch.tensor([[.2, -.4], [.5, .15]])
        old = torch.zeros_like(mean)
        sample = torch.tensor([[.6, -.2], [.1, -.25]])
        for noise in (1., .35):
            def logp(x):
                return torch.distributions.Normal(x, noise).log_prob(sample).sum(-1)
            torch.testing.assert_close(likelihood_ratio(mean, old, sample, noise), logp(mean)-logp(old))

    def test_travel_camera_changes_only_navigation_turns(self):
        from .dm_temporal import adjust
        controls = tuple(torch.randn(2, 4, d) for d in (2, 3, 3, 7))
        plan = torch.ones(2, 8)
        active = torch.tensor([True, False])
        full = adjust(controls, plan, active, 3.)
        limited = adjust(controls, plan, active, 3., travel_camera=0.)
        torch.testing.assert_close(full[0][0], limited[0][0])
        torch.testing.assert_close(controls[0][1], limited[0][1])
        self.assertFalse(torch.equal(full[0][1], limited[0][1]))
        for a, b in zip(full[1:], limited[1:]):
            torch.testing.assert_close(a, b)

    def test_temporal_zero_gain_has_identical_sampled_controls(self):
        from .decoder import Decoder
        from .dm_temporal import adjust
        controls = tuple(torch.randn(2, 4, d) for d in (2,3,3,7))
        initial = tuple(t.clone() for t in controls)
        output = adjust(controls, torch.randn(2, 8), torch.tensor([True, False]), 0.)
        decode = Decoder(.0, .7, 'move')
        before, after = [decode(c, torch.Generator().manual_seed(42)) for c in (initial, output)]
        torch.testing.assert_close(after, before, atol=0., rtol=0.)

    def test_decoded_action_feedback_resets_per_world(self):
        from .decoder import Decoder
        from .dm_steering import Steering, SteeredDecoder
        axes = torch.zeros(2, 4, 3)
        params = torch.zeros(2, 4, 2), axes, axes, torch.ones(2, 4, 7)
        fn = SteeredDecoder(Steering(feedback=4., retention=.5), Decoder(temp=0.), axes, 0)
        first = fn(params, None, torch.ones(2, dtype=torch.bool), torch.ones(2))
        second = fn(params, None, torch.tensor([True, False]), torch.ones(2))
        self.assertEqual(first[:, 0, 9].tolist(), [1., 1.])
        self.assertEqual(second[:, 0, 9].tolist(), [1., 0.])
        self.assertTrue(params[3].eq(1).all())

    def test_scoring_streak_and_visited_cells_across_lives(self):
        from .rl_dm_behavior import life_scores, distinct_destinations
        rec = np.zeros((6, 1, 6), np.float32)
        rec[[0, 2, 4], 0, 3] = 1
        rec[2, 0, 4] = 1
        best, scoring = life_scores(rec)
        self.assertEqual((best[0], scoring[0]), (2, 2))
        pos = np.zeros((6, 1, 5))
        pos[:, 0, 0] = [50, 250, 450, 900, 250, 450]
        novel = np.array([1, 1, 0, 1, 1, 0], dtype=bool)[:, None]
        self.assertEqual(distinct_destinations(pos, novel)[0], 2)

    def test_paired_search_uses_score_differences_in_the_same_world(self):
        from .rl_dm_search import candidates, gradient, CENTER
        x = np.zeros((2, 4, len(CENTER)))
        x[:, :, 2] = 1.
        pair = candidates(CENTER, x)
        np.testing.assert_allclose(pair.mean(1), np.broadcast_to(CENTER, x.shape))
        value = pair[..., 2] + np.arange(4)
        g = gradient(value, x)
        self.assertGreater(g[2], 0.)
        np.testing.assert_array_equal(gradient(value[:, ::-1], x), -g)
        np.testing.assert_array_equal(gradient(value*0., x), np.zeros_like(g))

    def test_search_midrank_reward_and_outright_first(self):
        from .rl_dm_search import standing_reward
        from .rl_dm_score import standings
        for players in (3, 24):
            bots = np.ones((4, players-1), dtype=int)
            bots[3, 1:] = 0
            board = standings([2, 1, 0, 1], bots)
            np.testing.assert_allclose(standing_reward(board, players),
                                       [1., 0., -.5, .5-.5/(players-1)])

    def test_search_replays_the_bundled_temporal_policy(self):
        from types import SimpleNamespace
        from .dm_temporal import TemporalHead
        from .dm_steering import Steering
        from .decoder import Decoder
        from .rl_dm_score import make_steering
        actor = SimpleNamespace(rgb=torch.zeros(2, 1), threshold=0.,
                                point=torch.zeros(2, 3), hidden=torch.zeros(2, 8))
        cfg = SimpleNamespace(threshold=0., gain=3., travel_camera=.4)
        net = TemporalHead(8, 24)
        torch.nn.init.constant_(net.actor.bias, .3)
        steer = make_steering(actor, Decoder(temp=0.), Steering(), net.export(), cfg)
        controls = tuple(torch.zeros(2, 4, d) for d in (2, 3, 3, 7))
        args = controls, None, torch.ones(2, dtype=torch.bool), torch.tensor([1., -1.])
        first = steer(*args)
        self.assertGreater(float(first[0, 0, 0]), 0.)
        self.assertAlmostEqual(float(first[1, 0, 0]/first[0, 0, 0]), .38*.4/.075, places=5)
        steer.reset_match()
        self.assertIsNone(steer.state)
        torch.testing.assert_close(first, steer(*args))
        self.assertIsNone(make_steering(actor, Decoder(), Steering(), None, cfg))

    def test_visual_adapter_has_independent_memory_and_delegation(self):
        from .dm_local import Calibration
        weights = torch.zeros(2, Calibration.width)
        weights[:, 9] = 1.
        adapter = Calibration(weights, [.2, 1.])
        xy = torch.zeros(2, 4, 2)
        axes = torch.ones(2, 4, 3)
        controls = xy, axes, axes, torch.zeros(2, 4, 7)
        base = tuple(torch.zeros_like(x) for x in controls)
        point = torch.tensor([[160., 120., 0.], [150., 115., .5]])
        score = torch.ones(2)
        for i in range(2):
            out = adapter(controls, point, score, torch.tensor([True, False]), 0.)
        local, _ = adapter.select(out, base, point, score, 0.)
        self.assertEqual(local[3][:, 0, 5].tolist(), [-.5, -.5+1/16])
        self.assertEqual(local[1][:, 0, 1].tolist(), [1., 0.])
        point[1, 2] = 2.
        _, selected = adapter.select(out, base, point, score, 0.)
        self.assertEqual(selected.tolist(), [1., 0.])
        self.assertFalse(controls[3].any())

    def test_solo_first_excludes_ties_and_counts_negative_margins(self):
        from .rl_dm_score import standings
        board = standings([10, 4, 0, 6], np.array([[8, 5, 2], [4, 4, 1], [1, 2, 4], [6, 6, 6]], dtype='u8'))
        np.testing.assert_array_equal(board['first'], [1, 0, 0, 0])
        np.testing.assert_array_equal(board['tied_first'], [0, 1, 0, 1])
        np.testing.assert_array_equal(board['rank'], [1, 2, 4, 2.5])
        np.testing.assert_array_equal(board['leader_gap'], [-2, 0, 4, 0])
        np.testing.assert_array_equal(board['top_three'], [1, 1, 0, 0])

    def test_smoothing_uses_last_issued_velocity_and_clears_on_reset(self):
        from .decoder import Decoder
        from .dm_steering import Steering, SteeredDecoder, smoothing_matrix
        torch.testing.assert_close(smoothing_matrix(0), torch.eye(4, 5))
        mat = smoothing_matrix(4.)
        torch.testing.assert_close(mat @ torch.ones(5), torch.ones(4))
        # A step should be eased without introducing a reversal.
        out = mat @ torch.tensor([10., 10., 10., 10., 0.])
        self.assertTrue(0 < float(out[0]) < 10 and (out > 0).all())
        axes = torch.zeros(2, 4, 3)
        params = (torch.ones(2, 4, 2), axes, axes, torch.zeros(2, 4, 7))
        fn = SteeredDecoder(Steering(4., 1., .5), Decoder(temp=0.), axes, 0)
        confidence = torch.tensor([1., -1.])
        first = fn(params, None, torch.ones(2, dtype=torch.bool), confidence)
        second = fn(params, None, torch.tensor([True, False]), confidence)
        torch.testing.assert_close(first[0], second[0])
        self.assertGreater(float(second[1, 0, 0]), float(first[1, 0, 0]))
        self.assertEqual(second[:, 0, 3].tolist(), [0., 1.])

    def test_settle_preserves_steady_velocity_and_resets_history(self):
        from .dm_steering import Steering, SteeredDecoder, settle
        from .decoder import Decoder
        plan = torch.full((2, 4, 2), .1)
        plan[1] = 10
        torch.testing.assert_close(settle(plan, plan[:, :1], .92), plan)
        gated = settle(plan, torch.zeros_like(plan[:, :1]), .92)
        self.assertLess(float(gated[0, 0, 0]), .02)
        self.assertGreater(float(gated[1, 0, 0]), 9.9)
        axes = torch.zeros(2, 4, 3)
        params = (plan, axes, axes, torch.zeros(2, 4, 7))
        fn = SteeredDecoder(Steering(settle=.92), Decoder(temp=0.), axes, 0)
        first = fn(params, None, torch.ones(2, dtype=torch.bool), None)
        later = fn(params, None, torch.tensor([True, False]), None)
        torch.testing.assert_close(first[0], later[0])
        torch.testing.assert_close(first[:, :, :2], gated)

    def test_route_support_excludes_revisits_and_respawns(self):
        from .rl_dm_routes import progress, cell
        pos = np.zeros((7, 1, 5), np.float32)
        pos[:, 0, 0] = [190, 195, 190, 195, 575, 578, 575]
        rec = np.zeros((7, 1, 6), np.float32)
        rec[..., 5] = 4
        rec[3, 0, 4] = 1
        support = np.zeros((CELLS, CELLS), np.float32)
        a, b = cell(pos[:2, 0, :2])
        support[a, b] = .75
        supported, novel = progress(pos, rec, support)
        np.testing.assert_array_equal(supported[:, 0], [.75, 0, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(novel[:, 0], [1, 0, 0, 0, 1, 0, 0])

    def test_longer_routes_cannot_cross_a_gap_or_repeat_a_cell(self):
        from .rl_dm_routes import chains
        cc = np.asarray([[1, 2, 2, 3, 4], [1, 2, 2, 3, 4], [1, 2, 2, 3, 1]]).T
        live = np.ones((4, 3), bool)
        live[1, 1] = False
        tick, lane, keys = chains(cc, live)
        np.testing.assert_array_equal(tick, [3])
        np.testing.assert_array_equal(lane, [0])
        self.assertEqual(keys[0], ((CELLS+2)*CELLS+3)*CELLS+4)

    def test_visual_recovery_resets_on_scene_change_and_new_life(self):
        from .decoder import Decoder
        from .dm_steering import Steering, SteeredDecoder
        view = torch.zeros(3, 240, 320, 3, dtype=torch.uint8)
        steer = SteeredDecoder(Steering(recover=2.), Decoder(), view, 0.)
        nav = torch.ones(3, dtype=torch.bool)
        steer.recovery(nav, nav)
        for i in range(15):
            view[1].fill_(255*(i%2))
            detour = steer.recovery(~nav, nav)
        self.assertTrue(detour[0] and detour[2])
        self.assertEqual(detour[1], 0.)
        nav[0] = False
        resume = steer.recovery(torch.tensor([False, False, True]), nav)
        torch.testing.assert_close(resume, torch.zeros(3))

    def test_reward_windows_ignore_wraparound_contact_and_deaths(self):
        from .rl_dm_motion import windows, rewards, SHAPE
        from .rl_dm_fit import discounted
        pos = np.zeros((17, 3, 5), np.float32)
        pos[:, :, 0] = np.arange(17)[:, None]*10
        pos[0, :, 3], pos[1:, :, 3] = 179, -179
        rec = np.zeros((17, 3, 6), np.float32)
        rec[..., 5] = 4
        rec[6, 1, 4] = rec[6, 2, 0] = 1
        f, valid = windows(pos, rec, rec[..., 3])
        np.testing.assert_array_equal(valid, [[1, 0, 1]])
        np.testing.assert_allclose(f[0, 0, [0, 1, 3]], [160., 1., 2.])
        self.assertLess(f[0, 0, 2], -.99)
        _, style = rewards(pos, rec, rec[..., 3], np.ones(np.prod(SHAPE)), np.zeros((CELLS, CELLS)))
        np.testing.assert_array_equal(style.sum(0), [1, 0, 0])
        after = np.zeros((17, 3))
        after[-1] = 1
        np.testing.assert_array_equal(discounted(after, rec[..., 4], 1.)[0], [1, 0, 1])

    def test_inactive_seconds_exclude_combat_and_overlapping_windows(self):
        from .rl_dm_compare import inactive
        data = np.zeros((160, 3, 6))
        pose = np.zeros((160, 3, 5))
        data[:, 1, 0] = 1
        data[19::35, 2, 4] = 1
        np.testing.assert_array_equal(inactive(data, pose), [[100, 10], [0, 0], [0, 0]])

    def test_solo_scoring_counts_all_other_slots_as_native(self):
        from .rl_dm_score import ffa_counts
        end = np.zeros((2, 8))
        end[:, 6] = [23, 7]
        events = np.zeros((2, 2, 24), dtype=np.uint8)
        events[0, 0, 4] = 24
        events[0, 1, 23] = 8
        events[1, 1, 7] = 24
        trace = np.zeros((2, 2, 6))
        trace[0, :, 3] = 1
        trace[1, 1, 4] = 1
        leaders = []
        counts = ffa_counts(events, end, trace, 1, leaders=leaders)
        kills, deaths = leaders[0]
        np.testing.assert_array_equal(kills, [[0, 0], [0, 1]])
        np.testing.assert_array_equal(deaths, [[0, 1], [0, 0]])
        self.assertEqual((counts['vs_native_kills'], counts['vs_native_deaths'], counts['policy_vs_policy']),
                         (2, 1, 0))
        # One outright win and one tie for first. The model slot differs by world.
        self.assertEqual((counts['rank_sum'], counts['bot_kills'], counts['above_median']), (2.5, 1, 2))

    def test_short_success_weight_resets_on_death(self):
        from .rl_dm_local import returns
        rec = torch.zeros(5, 2, 6)
        rec[2, 0, 4] = 1
        rec[3, :, 3] = 1
        future = returns(rec)
        torch.testing.assert_close(future[:, 0], torch.tensor([0., 0., 0., 1., 0.]))
        torch.testing.assert_close(future[:, 1], torch.tensor([.512, .64, .8, 1., 0.]))

    def test_ffa_separates_cross_controller_eliminations(self):
        from .rl_dm_score import ffa_counts
        end = np.zeros((4, 8))
        end[:, 6] = [0, 1, 2, 3]
        events = np.zeros((1, 2, 4), dtype=np.uint8)
        events[0, 0, 2] = 1  # learned 0 defeats native 2 of the same appearance
        events[0, 0, 1] = 1  # learned vs learned
        events[0, 1, 2] = 1  # native 0 defeats learned 2
        events[0, 1, 0] = 2  # native vs native
        trace = np.zeros((1, 4, 6))
        trace[0, 0, 3] = 2
        trace[0, [1, 2], 4] = 1
        self.assertEqual(ffa_counts(events, end, trace, 2), dict(
            vs_native_kills=1, vs_native_deaths=1, policy_vs_policy=1,
            native_vs_native=1, suicides=0, same_appearance=2, policy_falls=0, native_falls=0))
        trace[0, 0, 3] = 1
        with self.assertRaises(ValueError):
            ffa_counts(events, end, trace, 2)

    def test_falls_are_not_native_eliminations(self):
        from .rl_dm_score import ffa_counts
        end = np.zeros((1, 8))
        events = np.zeros((1, 1, 24), dtype=np.uint8)
        events[0, 0, :2] = 31
        trace = np.zeros((1, 1, 6))
        trace[0, 0, 4] = 1
        row = ffa_counts(events, end, trace, 1)
        self.assertEqual((row['policy_falls'], row['native_falls'], row['vs_native_deaths']), (1, 1, 0))
        self.assertEqual((row['rank_sum'], row['zero_kills'], row['bot_kills']), (12.5, 1, 0))
        events[0, 0, 0] = 0
        with self.assertRaises(ValueError):
            ffa_counts(events, end, trace, 1)

    def test_rgb_head_uses_only_current_image(self):
        from .dm_local import Local
        head = Local(pixels=True).eval()
        rgb = torch.randint(0, 256, (2, 240, 320, 3), dtype=torch.uint8)
        with torch.no_grad():
            out = head(rgb)
            self.assertEqual(out.shape, (2, 1200, 4))
            torch.testing.assert_close(head(rgb[:1]), out[:1], rtol=1e-5, atol=1e-6)
            score, point = head.read(out)
            self.assertTrue(torch.isfinite(score).all() and torch.isfinite(point).all())

    def test_spatial_preference_preserves_threshold_and_confidence(self):
        from .dm_local import Local
        head = Local()
        outputs = torch.zeros(3, 300, 4)
        outputs[:, 0, 0] = torch.tensor([2., 2., .45])
        outputs[:, 149, 0] = torch.tensor([1., .5, .25])
        preference = torch.zeros(300)
        preference[0] = 4.
        score, point = head.read(outputs, preference, .5)
        torch.testing.assert_close(score, torch.tensor([1., 2., .45]))
        torch.testing.assert_close(point[:, :2], head.centers[[149, 0, 0]])
        for a, b in zip(head.read(outputs), head.read(outputs, 0*preference, .5)):
            torch.testing.assert_close(a, b)

    def test_patch_readout_and_empty_scene(self):
        from .dm_local import Local
        head = Local()
        out = torch.zeros(2, 300, 4)
        out[0, 20, :3] = torch.tensor([2., .25, -.25])
        out[1, 299, :3] = torch.tensor([3., 0., 0.])
        score, point = head.read(out)
        self.assertEqual(score.tolist(), [2., 3.])
        self.assertEqual(point.tolist(), [[12., 20., 0.], [312., 232., 0.]])
        labels = torch.zeros(2, 12, 4)
        actions = torch.zeros(2, 4, 11)
        out = head(torch.zeros(2, 300, 384))
        loss = head.loss(out, labels, actions, torch.tensor([4, 1]))
        self.assertEqual([x.item() for x in loss[1:]], [0., 0.])
        labels[1, 2] = torch.tensor([312., 232., 512., 1.])
        loss = head.loss(out, labels, actions, torch.tensor([4, 1]))
        sum(loss).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in head.parameters()))

    def test_traversal_ignores_respawn_jump(self):
        from .rl_dm_score import movement
        poses = np.zeros((34, 1, 5))
        data = np.zeros((34, 1, 6))
        data[16, 0, 4] = 1
        poses[:17, 0, 0] = np.arange(17)*5
        poses[17:, 0, 0] = 1500
        poses[17:, 0, 3] = 180
        row = movement(poses, data)
        self.assertEqual((row['windows'], row['speed'], row['displacement_per_s']), (2, 40, 40))
        self.assertEqual((row['stalled_pct'], row['yaw_per_s']), (50, 0))

    def test_quiet_stalls_exclude_contact_and_respawn(self):
        from .rl_dm_score import movement
        poses = np.zeros((49, 4, 5))
        data = np.zeros((49, 4, 6))
        data[4, 0, 0] = 1
        data[40, 1, 4] = 1
        poses[:, 2, 0] = np.arange(49)*5
        poses[:, 3, 3] = np.arange(49)*9
        row = movement(poses, data)
        self.assertEqual((row['quiet_windows'], row['quiet_stuck_pct'], row['quiet_spin_pct']), (2, 50, 50))

    def test_imitation_masks_at_respawn(self):
        from .rl_dm_bc import masks
        reset = torch.tensor([[False, False, True, False]])
        (mask, pos) = masks(reset)
        self.assertEqual(pos.tolist(), [[0, 1, 0, 1]])
        self.assertFalse(mask[0, 0, 8:, :8].any())
        self.assertTrue(mask[0, 0, 15, 8:16].all())
        self.assertFalse(mask[0, 0, 8, 9])

    def test_fixed_dm_config(self):
        from .rl_dm4 import arguments
        args = arguments(['trial', '--checkpoint', 'team63_dm_damage/500000'])
        self.assertEqual((args.dm_spacing, args.dm_reaction), LEVELS[1])
        self.assertTrue(args.fixed_dm)
        self.assertEqual((args.dm_seats, args.arm, args.minutes, args.interval), (12, 'dm_damage', 120, 30))

    def test_distributed_world_aggregation_and_seed_check(self):
        from .rl_dm4 import report
        data = np.zeros((FRAMES, 36, 6), np.float32)
        data[..., 5] = 4
        data[4, 2, 1] = 30
        data[4, 2, 3] = 1
        end = np.zeros((36, 8), np.float32)
        end[:, 1] = 1
        end[:, 4] = FRAMES*4
        visits = np.zeros(data.shape[:2], dtype=bool)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for rank in range(4):
                end[:, 5] = np.arange(36)//12 <= rank % 2
                end[:, 6] = 12*end[:, 5] + np.arange(36)%12
                for tag in ('baseline', 'minute-30'):
                    (path/f'{tag}-r{rank}.json').write_text(json.dumps(dict(seed=rank)))
                    np.savez(path/f'{tag}-r{rank}.npz', records=data, new_areas=visits, outcome=end)
            result = report(path, 'minute-30')
            self.assertEqual((result['kills'], result['damage'], result['player_minutes']), (4, 120, 144))
            self.assertEqual(len(result['matches']), 12)
            (path/'minute-30-r2.json').write_text(json.dumps(dict(seed=123)))
            with self.assertRaisesRegex(ValueError, 'changed evaluation seed'):
                report(path, 'minute-30')

    def test_comparison_requires_paired_starts_and_complete_episodes(self):
        data = np.zeros((FRAMES, 12, 6), np.float32)
        data[..., 5] = 4
        end = np.zeros((12, 8), np.float32)
        end[:, 1] = 1
        end[:, 4] = FRAMES*4
        visits = np.zeros(data.shape[:2], dtype=bool)
        settings = [*LEVELS, (0, 12)]
        with tempfile.TemporaryDirectory() as tmp, patch('model6.rl_dm_report.OUT', Path(tmp)):
            for name, cfg in zip(('easy', 'medium', 'normal', 'original'), settings):
                path = Path(tmp)/'persistent'/f'test_{name}'
                path.mkdir(parents=True)
                meta = dict(level=name, spacing=cfg[0], reaction=cfg[1], seats=12, compare=True,
                            checkpoint='policy', checkpoint_hash='abc', reference='initial',
                            hashes={}, seeds=[10, 11], worlds=2)
                (path/'run.json').write_text(json.dumps(meta))
                for side, seed in enumerate(meta['seeds']):
                    end[:, 5] = side
                    end[:, 6] = side*12 + np.arange(12)
                    for label in ('initial', 'policy'):
                        np.savez(path/f'{label}-{seed}.npz', records=data, new_areas=visits, outcome=end)
            self.assertEqual(compare('test')['levels']['easy']['policy']['starts'], 24)
            changed = path/'policy-11.npz'
            np.savez(changed, records=data, new_areas=visits, outcome=end[::-1])
            with self.assertRaises(AssertionError):
                compare('test')
            np.savez(changed, records=data[:-1], new_areas=visits, outcome=end)
            with self.assertRaisesRegex(ValueError, 'incomplete world'):
                compare('test')

    def test_world_pooling_keeps_player_lives_separate(self):
        first = np.zeros((160, 1, 6), np.float32)
        first[..., 5] = 4
        second = first.copy()
        first[0, 0, 0] = 1
        first[-1, 0, 1] = 30
        second[0, 0, 1:5] = (10, 100, 1, 1)
        seen = np.zeros(first.shape[:2], dtype=bool)
        seen[10] = True
        row = aggregate([first, second], [seen, np.zeros_like(seen)])
        self.assertEqual((row['starts'], row['completed_lives']), (3, 1))
        self.assertEqual((row['kills'], row['kills_after_leaving']), (1, 0))
        self.assertEqual((row['damage'], row['damage_after_leaving']), (40, 30))
        self.assertEqual((row['outgoing'], row['mutual']), (2, 1))
        self.assertEqual((row['damage_per_min'], row['areas_per_min']), (120, 3))
        self.assertEqual((row['dead_by_1s_pct'], row['no_contact_10s_pct']), (33.33, 0))

    @unittest.skipUnless((TEAM_BUILD/'libeval_sim.so').is_file(), 'requires the evaluation build')
    def test_eval_library_layout(self):
        original = ct.CDLL(str(TEAM_BUILD/'libteam.so'))
        updated = ct.CDLL(str(TEAM_BUILD/'libeval_sim.so'))
        self.assertEqual(updated.m63_bytes(), original.m63_bytes())
        self.assertEqual(updated.m62_check(), 0)
        self.assertTrue(updated.m63_respawn)
        self.assertTrue(updated.m64_respawn)

    def test_curriculum_is_opt_in(self):
        from .rl_team import arguments
        defaults = arguments(['trial', '--arm', 'dm'])
        self.assertEqual((defaults.dm_seats, defaults.dm_spacing, defaults.dm_curriculum), (15, 0, False))
        tuned = arguments(['trial', '--arm', 'dm_damage', '--dm-curriculum'])
        self.assertEqual((tuned.dm_seats, tuned.dm_spacing, tuned.dm_curriculum), (12, None, True))
        override = arguments(['trial', '--arm', 'dm', '--dm-curriculum', '--dm-spacing', '700'])
        self.assertEqual(override.dm_spacing, 700)

    def test_curriculum_and_spacing_override(self):
        schedule = Schedule(12, 2_000_000)
        # Three worlds of 12 policy players, synchronized minute boundaries.
        n = 36*FRAMES
        self.assertEqual([schedule.settings(i*n) for i in (0, 19, 20, 38, 39, 58)],
                         [LEVELS[j] for j in (0, 0, 1, 1, 2, 2)])
        self.assertEqual(Schedule(12, 300, 555).settings(100), (555, 44))
        with self.assertRaises(ValueError):
            Schedule(16, 300)

    def test_spawn_latency_and_censoring(self):
        data = np.zeros((320, 2, 6))
        data[..., 5] = 4
        data[0, 0, 0] = 1
        data[15, 0, 4] = 1
        data[16+48, 0, 1] = 30
        data[318, 1, 4] = 1
        # This life starts too late to count in the one-second rate.
        data[319, 1, 4] = 1
        row = spawn_stats(data)
        self.assertEqual(row['starts'], 4)
        self.assertEqual(row['visible_at_start_pct'], 25.)
        self.assertEqual(row['first_damage_s'], 3.062)
        self.assertEqual(row['dead_by_1s_pct'], 33.33)
        self.assertEqual(row['contact_by_3s_pct'], 33.33)
        self.assertEqual(row['no_contact_10s_pct'], 33.33)
        self.assertIsNone(spawn_stats(data[:1, 1:])['first_contact_s'])

    def test_cross_update_stats(self):
        data = np.zeros((FRAMES*2, 2, 6), dtype=np.float32)
        data[..., 5] = 4
        data[110:150, 0, 0] = 1
        data[FRAMES+2, 1, 1] = 10
        stats = EpisodeStats(2)
        self.assertIsNone(stats.append(data[:128], 80, 480))
        first = stats.append(data[128:FRAMES+64], 80, 480)
        second = stats.append(data[FRAMES+64:], 44, 600)
        self.assertEqual((first['sightings'], first['outgoing'], first['reaction_ticks']), (1, 0, 80))
        self.assertEqual((second['sightings'], second['outgoing'], second['reaction_ticks']), (0, 1, 44))
        self.assertEqual(second['first_damage_s'], .188)

    @unittest.skipUnless((DM_BUILD/'libcurriculum.so').is_file(), 'requires the private 30-player build')
    def test_curriculum_library_layout(self):
        legacy = ct.CDLL(str(TEAM_BUILD/'libteam.so'))
        updated = ct.CDLL(str(DM_BUILD/'libcurriculum.so'))
        self.assertEqual(updated.m63_bytes(), legacy.m63_bytes())
        self.assertEqual(updated.m62_check(), 0)
        self.assertTrue(updated.m64_respawn)

    def test_wrap_and_independent_resets(self):
        torch.manual_seed(7)
        net = Student(1).eval()
        net.c = replace(net.c, context=5)
        for block in net.blocks:
            block.packed_decode = True
        x = torch.randn(3, 12, 300, 384)
        flow = torch.randn(3, 12, net.c.motion_dim)
        reset = torch.zeros(3, 12, dtype=torch.bool)
        reset[1, [5, 9]] = True
        reset[2, [7, 10]] = True
        cache = net.new_cache(3)
        expected = []
        with torch.no_grad():
            for i in range(12):
                if i == 7:
                    kv, length = [z.clone() for z in cache]
                actual, _ = net.features(x[:, i:i+1], flow[:, i:i+1], cache, reset[:, i])
                if i >= 7:
                    expected.append(actual)
        replay = net.observe(x[:, 7:], None, None, motion=flow[:, 7:], prefix=kv,
                             packed=sequence_mask(length, reset[:, 7:], 5))
        torch.testing.assert_close(replay, torch.cat(expected, 1), atol=2e-5, rtol=2e-5)
        replay.sum().backward()
        self.assertTrue(all(b.qkv.weight.grad.abs().sum() > 0 for b in net.blocks))

    def test_contact_duration_and_no_contact(self):
        data = np.zeros((64, 2, 6))
        data[..., 5] = 4
        data[:16, 0, 0] = 1
        data[19, 0, 0] = 1
        data[36:42, 0, 0] = 1
        data[40, 0, 1] = 4
        data[41, 0, 4] = 1
        data[42, 0, 0] = 1
        row = contacts(data)
        self.assertEqual((row['sightings'], row['exchanges'], row['no_sighting']), (3, 1, 1))
        self.assertEqual(row['player_seconds'], 8)
        self.assertEqual(row['seconds_per_sighting'], 2.67)

    def test_outgoing_and_mutual_contacts(self):
        data = np.zeros((64, 2, 6))
        data[..., 5] = 4
        data[4, 0, 1] = 5
        data[6, 0, 2] = 10
        data[7, 0, 4] = 1
        data[8, 0, 1] = 20
        data[0, 1, 2] = 15
        row = contacts(data)
        self.assertEqual((row['exchanges'], row['outgoing'], row['mutual']), (3, 2, 1))
        self.assertEqual(row['seconds_per_outgoing'], 4)

    def test_completed_lives(self):
        data = np.zeros((64, 2, 6))
        data[..., 5] = 4
        data[[15, 47], 0, 4] = 1
        data[42, 0, 0] = 1
        data[48:, :, 1] = 1
        areas = np.zeros((64, 2), dtype=bool)
        areas[16] = True
        row = lives(data, areas)
        self.assertEqual((row['completed_lives'], row['median_life_s']), (2, 1.5))
        self.assertEqual((row['deaths_within_1s'], row['deaths_unseen']), (1, 1))
        self.assertEqual((row['deaths_in_spawn_cell'], row['lives_with_damage']), (1, 0))

    def test_credit_after_a_visit_stays_within_one_life(self):
        data = np.zeros((8, 1, 6))
        data[[2, 4, 5, 6, 7], 0, 3] = 1
        data[[4, 7], 0, 4] = 1
        areas = np.zeros((8, 1), dtype=bool)
        areas[[2, 6], 0] = True
        result = exploration(data, areas)
        self.assertEqual(result['kills_after_leaving'], 2)
        self.assertEqual(result['cells_per_start'], 1.)

    def test_respawn_is_not_movement(self):
        rec = torch.zeros(1, 3, 6)
        rec[..., 5] = 4
        rec[0, 0, 3] = 1
        rec[0, 1, 4] = 1
        origin = torch.zeros(1, 3, 2)
        reward, move = deathmatch_reward(rec, origin, origin+50)
        self.assertEqual(move.tolist(), [[1., 0., 1.]])
        self.assertEqual(reward[0, 1], -.5)
        self.assertGreater(reward[0, 0], 1.)
        rec[0, :, 1] = torch.tensor([25., 0., 200.])
        shaped, _ = deathmatch_reward(rec, origin, origin+50, credit_damage=True)
        torch.testing.assert_close(shaped - reward, torch.tensor([[.125, 0., .5]]))

    def test_visit_once_per_life_and_bonus_cap(self):
        visits = Visits(1, 2, 'cpu')
        event = torch.ones(1, 2, 8)
        event[..., 1] = 0
        pose = torch.zeros(1, 2, 2)

        def move(x):
            after = pose.clone()
            after[..., 0] = x*SIZE
            result = visits.step(pose, after, event)
            pose.copy_(after)
            return result

        self.assertFalse(move(0)[0].any())
        self.assertTrue(move(1)[0].all())
        self.assertFalse(move(0)[0].any())
        self.assertFalse(move(1)[0].any())
        event[0, 0, 7] = 0
        self.assertFalse(move(0)[0].any())
        event[0, 0, 7] = 1
        pose[0, 0, 0] = -9*SIZE
        self.assertEqual(move(1)[0].tolist(), [[True, False]])
        for i in range(2, 11):
            self.assertTrue((move(i)[1] > 0).all())
        new, credit = move(11)
        self.assertTrue(new.all())
        self.assertFalse(credit.any())

    def test_team_bonus_once_per_cell_and_phase(self):
        shape = (BANDS*2, CELLS)
        tables = (torch.ones(shape), torch.zeros(1).expand(*shape, 80),
                  torch.zeros(BANDS*2, 45), torch.zeros(BANDS*2))
        r = Rewards(tables, 2, 'human')
        pose = torch.zeros(2, 5, 14)
        event = torch.zeros(2, 5, 8)
        event[..., 0] = 4
        action = torch.zeros(2, 5, 4, 11)
        side = torch.tensor([0., 1.])

        def step(i, pre=False, post=False):
            return r.step(pose, side, torch.full((2,), i), torch.full((2,), pre),
                          torch.full((2,), post), action, event)[1]

        self.assertFalse(step(0).any())
        pose[..., 0] += 200
        first = step(1, post=True)
        torch.testing.assert_close(first[:, 1], torch.tensor([.15, -.15]))
        torch.testing.assert_close(first[:, 2], torch.full((2,), .005))
        self.assertFalse(step(2, True, True).any())
        self.assertFalse(step(0).any())
        self.assertFalse(step(1).any())
        pose[..., 0] -= 200
        self.assertGreater(step(2)[0, 2], 0.)

    def test_no_style_or_position_after_transition(self):
        tables = (torch.ones(BANDS*2, CELLS), torch.ones(1).expand(BANDS*2, CELLS, 80),
                  torch.ones(BANDS*2, 45)/45., torch.zeros(BANDS*2))
        r = Rewards(tables, 1, 'human')
        step = lambda pre: r.step(torch.zeros(1, 5, 14), torch.zeros(1), torch.tensor([15]),
            torch.tensor([pre]), torch.tensor([pre]), torch.zeros(1, 5, 4, 11),
            torch.ones(1, 5, 8))[1]
        self.assertGreater(step(False)[0, 3], 0)
        self.assertFalse(step(True)[0, 3:].any())
