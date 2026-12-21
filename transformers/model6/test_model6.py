import json
import unittest
from dataclasses import replace
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .alignment import flow, correlations, LAGS
from .data import audio_window
from .index import partition
from .policy import Policy, Config, bins, degrees, log_prob, labels, bc_loss, previous_actions, action_features
from .bc import scene_batch
from .mixed import Mixed, Permutations
from .motion import Motion
from .student_model import Student, turn_weights
from .student_train import split_clips
from .policy import packed_attention
from .student_data import occupancy, remove_opponents
from .teacher import Chunk, History, Teacher, state_features
from .perception import edit, tiles
from .recovery import Recovery
from .plan import PlanPolicy, Planner, Queue, neutral, windows
from .loop import controls
from .mouse import DECODERS, HEADS, decode, gated
from .render import Replay
from .score import predict, metrics, mouse_predictions, mouse_metrics
from .replay import SCHEMA, targets
from .subset import freeze


class Tests(unittest.TestCase):
    def test_mesh_item_categories(self):
        from .pov_data import family
        # The legacy profile has no per-item sprites for primary items.
        self.assertEqual(family('AWP'), family('AK-47'))
        names = ('unknown', 'USP-S', 'Flashbang', 'Knife', 'AWP', 'AK-47', 'M4A4', 'M4A1-S', 'SSG 08')
        self.assertEqual([family(s, True) for s in names], list(range(9)))

    def test_character_items(self):
        from .pov_data import item_id, ITEMS
        self.assertEqual(len(set(ITEMS.values())), 43)
        self.assertEqual([item_id(x) for x in ('AWP', 'AK-47', 'Knife', None, 'unknown')], [6, 4, 0, -1, -1])

    def test_character_status(self):
        from .mixed import view_status
        from .student_data import split_status
        status = np.arange(3 * 10 * 7, dtype=np.int32).reshape(3, 10, 7)
        rows = np.array([[1, 2], [0, 1]])
        slots = np.array([[3, 3], [8, 8]])
        meta = view_status(status, rows, slots)
        hud, items = split_status(torch.from_numpy(meta))
        np.testing.assert_array_equal(hud.numpy(), status[rows, slots, :6].reshape(-1, 6))
        np.testing.assert_array_equal(items.numpy(), status[rows, :, 6].reshape(-1, 10))
        self.assertTrue(hud.is_contiguous() and items.is_contiguous())
        legacy = view_status(status[..., :6], rows, slots)
        self.assertIsNone(split_status(torch.from_numpy(legacy))[1])
        np.testing.assert_array_equal(view_status(status, rows[0], 3), meta[0])

    def test_viewmodel_status(self):
        from .mixed import view_status
        from .student_data import split_status
        status = np.arange(4*10*11, dtype=np.int32).reshape(4, 10, 11)
        rows = np.array([[0,1],[2,3]])
        slots = np.array([[1,1],[7,7]])
        hud, items = split_status(torch.from_numpy(view_status(status, rows, slots)))
        np.testing.assert_array_equal(hud, status[rows, slots, :6].reshape(-1, 6))
        np.testing.assert_array_equal(items[:, :10], status[:, :, 6])
        np.testing.assert_array_equal(items[:, 10:], status[rows, slots, 7:].reshape(-1, 4))
        self.assertTrue(items.is_contiguous())

    def test_animation_timing(self):
        from .pov_data import animation_status
        tick = np.array([4,8,12,16,20,24,28,40,44])[:, None]
        player = np.array([1]*6+[2]*3)[:, None]
        item = np.array([0,5,5,5,5,5,5,6,6])[:, None]
        scope = item == 6
        reload = (tick == 20) | (tick == 24)
        shot = (tick >= 16).astype(float)
        result = animation_status(tick, player, item, scope, reload, shot)[:, 0]
        np.testing.assert_array_equal(result[:,0], scope[:,0])
        np.testing.assert_array_equal(result[:,1], [-1,0,62,-1,-1,-1,-1,-1,-1])
        np.testing.assert_array_equal(result[:,2], [-1,-1,-1,-1,0,62,-1,-1,-1])
        np.testing.assert_array_equal(result[:,3], [-1,-1,-1,0,-1,-1,-1,-1,-1])
        truncated = animation_status(*(x[:4] for x in (tick, player, item, scope, reload, shot)))
        np.testing.assert_array_equal(result[:4], truncated[:,0])

    def test_mesh_styles(self):
        from .random_views import RandomViews
        sample = RandomViews(137, 'cpu').sample(256, 16)
        self.assertEqual(sample.shape, (4096, 8))
        torch.testing.assert_close(sample, RandomViews(137, 'cpu').sample(256, 16))
        clips = sample.reshape(256, 16, 8)
        torch.testing.assert_close(clips, clips[:, :1].expand_as(clips))
        self.assertEqual(len(torch.unique(clips[:, 0], dim=0)), 256)
        self.assertTrue(((clips[:, 0, 6:] == 0).any(0)).all())
        self.assertTrue(((clips[:, 0, 6:] > 0).any(0)).all())

    def test_pov_display_tables(self):
        from .pov_atlas import displays, numbers
        hud = displays()
        self.assertEqual(hud.shape, (2, 6, 6, 240, 320, 4))
        self.assertFalse(np.array_equal(hud[0, 5, 5], hud[0, 4, 5]))
        self.assertTrue(np.all(hud[:, :, :, 45:105, :, 3] == 0))
        glyphs = numbers()
        self.assertEqual(glyphs.shape, (2, 4, 322, 12, 32, 4))
        self.assertFalse(glyphs[:, :, 321].any())  # unknown fields stay blank
        self.assertFalse(np.array_equal(glyphs[0, 3, 0], glyphs[0, 3, 100]))

    def test_pov_training_only(self):
        from .pov_atlas import foregrounds, SOURCE
        with TemporaryDirectory() as root:
            for name in ('train', 'dev'):
                folder = Path(root)/'paired_dust'/name
                folder.mkdir(parents=True)
                (folder/'clips.json').write_text(json.dumps([[[SOURCE, 0, 0], ['video', 0]]]))
            with self.assertRaisesRegex(ValueError, 'evaluation split'):
                foregrounds(root)

    def test_pov_replay_alignment(self):
        from types import SimpleNamespace
        from .mixed import replay_status
        with TemporaryDirectory() as root:
            demo = SimpleNamespace(sha='test', ids=np.array([[10, 20]]), tick=np.array([42]))
            status = np.zeros((1, 2, 6), np.int32)
            np.savez(Path(root)/'test.npz', tick=demo.tick, ids=demo.ids, status=status)
            np.testing.assert_array_equal(replay_status(Path(root), demo), status)
            demo.ids = demo.ids[:, ::-1]
            with self.assertRaises(AssertionError):
                replay_status(Path(root), demo)

    def setUp(self):
        torch.manual_seed(10)
        self.model = Policy(Config(width=48, layers=2, heads=6, kv=2, ff=96,
                                   context=3, patches=12, feature_dim=24)).eval()

    def inputs(self, t):
        return torch.randn(2, t, 12, 24), torch.randn(2, t, 2, 1500), torch.rand(2, t) > .3

    def test_student_counterfactual(self):
        state = torch.zeros(2, 108)
        state[:, [6, 15, 24]] = torch.tensor([2., 2., 3.])
        state[:, [7, 16, 25]] = 100
        state[:, -1] = torch.tensor([1, 2])
        bg = remove_opponents(state)
        self.assertEqual(bg[:, [7, 16, 25]].tolist(), [[100, 100, 0], [0, 0, 100]])
        self.assertEqual(state[:, 25].tolist(), [100, 100])
        rgb = torch.zeros(1, 240, 320, 3, dtype=torch.uint8)
        rgb[0, 80:82, 240:242] = 1
        rgb[0, 10, 10] = 1
        self.assertEqual(occupancy(rgb, torch.zeros_like(rgb)).nonzero().tolist(), [[0, 7]])

    def test_turn_rebalancing(self):
        x = torch.zeros(4, 2, 4, 2)
        mask = torch.ones(4, 2, 4, dtype=torch.bool)
        mask[:, 1, 3] = False
        x[:, 0, 0, 0] = -.5
        x[:, 1, 3, 1] = 9
        w = turn_weights(x, mask, torch.arange(4), 6)
        self.assertTrue((w[:2] == 1).all())
        self.assertAlmostEqual(float(w[2, 0, 0]/w[2, 0, 1]), 6, places=5)
        torch.testing.assert_close(w[2, 1, 1], w[2, 0, 1])
        torch.testing.assert_close((w*mask.sum(-1, keepdim=True)).sum(), 2*mask.sum().float())
        torch.testing.assert_close(turn_weights(x, mask, torch.arange(4), 1), torch.ones_like(w))

    def test_context_split(self):
        data = dict(flow=torch.ones(2, 64, 4), source=torch.tensor([2, 3]),
                    actions=torch.arange(128).reshape(2, 64, 1))
        small = split_clips(data, 16)
        self.assertEqual(small['source'].tolist(), [2]*4+[3]*4)
        self.assertEqual(small['actions'][:, 0, 0].tolist(), list(range(0, 128, 16)))
        self.assertEqual(small['flow'][:, 0].count_nonzero(), 0)
        self.assertTrue((small['flow'][:, 1:] == 1).all())

    @torch.no_grad()
    def test_paired_validation_matches_bc(self):
        from .student_eval import validation_loss
        model = Student(1).eval()
        patches = torch.randn(1, 32, 300, 384)
        flow = torch.randn(1, 32, 440)
        mouse = torch.randn(1, 32, 4, 2)
        actions = torch.zeros(1, 32, 4, 11)
        actions[..., :2] = mouse
        actions[:, 16:, :, 2] = 2
        actions[:, 16:, :, 6] = 1
        actual = validation_loss(model, patches.unbind(1), flow.unbind(1), mouse, actions.long())
        batch = split_clips(dict(patches=patches, flow=flow.clone(), actions=actions,
                                 live=torch.ones(1,32,4,dtype=torch.bool), source=torch.tensor([3])), 16)
        torch.testing.assert_close(actual, model.losses(batch)[0])

    def test_packed_decode(self):
        for heads, kv in ((8, 2), (12, 4)):
            q = torch.randn(3, 4, heads, 64).transpose(1, 2)
            k, v = torch.randn(2, 3, kv, 56, 64)
            mask = torch.rand(3, 1, 4, 56) > .3
            expected = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, enable_gqa=True)
            torch.testing.assert_close(packed_attention(q, k, v, mask), expected,
                                       rtol=1e-5, atol=1e-5)

    @torch.no_grad()
    def test_student_stream(self):
        patches = torch.randn(2, 4, 300, 384)
        flow = torch.randn(2, 4, 440)
        net = Student(3).eval()
        cache = net.new_cache(2)
        expected = net(patches, flow)
        output = [net(patches[:, i:i+1], flow[:, i:i+1], cache) for i in range(4)]
        torch.testing.assert_close(torch.cat(output, 1), expected, atol=1e-5, rtol=1e-5)
        fresh = net(patches[:, :1], flow[:, :1], cache, torch.tensor([True, False]))
        torch.testing.assert_close(fresh[0], expected[0, :1], atol=1e-5, rtol=1e-5)
        self.assertEqual(cache[1].tolist(), [1, 5])

    def test_student_masks(self):
        net = Student(3)
        batch = dict(patches=torch.randn(1, 2, 300, 384), flow=torch.randn(1, 2, 440),
                     actions=torch.zeros(1, 2, 4, 11), live=torch.tensor([[[True]*4, [False]*4]]),
                     ego=torch.randn(1, 2, 17), hidden=torch.randn(1, 2, 384),
                     logits=torch.randn(1, 2, 4, 15), source=torch.tensor([3]),
                     tiles=torch.zeros(1, 2, 12))
        loss = net.losses(batch)
        loss.sum().backward()
        self.assertGreater(net.latent.weight.grad.abs().sum(), 0)
        self.assertEqual(net.visible.weight.grad.abs().sum(), 0)
        for key in ('ego', 'hidden', 'logits', 'actions', 'patches', 'flow'):
            batch[key][:, 1] = 1
        batch['tiles'].fill_(1)
        torch.testing.assert_close(net.losses(batch), loss)

    def test_edit_region_indexing(self):
        x = torch.full((48, 240, 320, 3), 128, dtype=torch.uint8)
        changed, region, diameter = edit(x, torch.Generator().manual_seed(7))
        delta = (changed != x).any(-1)
        occupied = delta.view(48, 15, 16, 20, 16).any((2, 4))
        found = tiles(occupied.flatten(1)).any(2).squeeze(-1)
        torch.testing.assert_close(found, torch.nn.functional.one_hot(region, 12).bool())
        self.assertEqual(diameter.unique().tolist(), [6, 14])

    def test_region_cache_and_isolation(self):
        policy = Policy(replace(self.model.c, regions=True, patches=300))
        patches = torch.randn(2, 5, 300, 24)
        query = torch.randn(2, 48)
        a = policy.regions.read(query, patches[:, 0])
        patches[:, 0, 9*20+15] += 5
        b = policy.regions.read(query, patches[:, 0])
        self.assertEqual((a != b).any(-1).nonzero().tolist(), [[0, 7], [1, 7]])
        _, audio, present = self.inputs(5)
        h = policy.observe(patches, audio, present)
        h.square().sum().backward()
        self.assertTrue(all(p.grad is not None for p in policy.regions.parameters()))
        with torch.no_grad():
            cache = policy.new_cache(2)
            out = [policy.observe(patches[:, i:i+1], audio[:, i:i+1], present[:, i:i+1], cache=cache)
                   for i in range(5)]
            torch.testing.assert_close(torch.cat(out, 1), h, atol=2e-5, rtol=2e-5)

    @torch.no_grad()
    def test_causal_teacher(self):
        s = torch.randn(2, 6, 108)
        s[..., -1] = 2
        s[:, :2, 21] = torch.tensor([179., -179.])
        motion = state_features(s)[0]
        torch.testing.assert_close(motion[:, 1, 5], torch.full((2,), np.log(3), dtype=torch.float32))
        self.assertEqual(motion[:, 0, :3].count_nonzero(), 0)
        changed = s.clone()
        changed[:, 3:, :-1] += 1
        changed[..., 90:107] *= 10
        for mode in ("motion", "ego", "scene"):
            teacher = Teacher(mode)
            expected = teacher.observe(s)
            torch.testing.assert_close(teacher.observe(changed)[:, :3], expected[:, :3])
            if mode == "motion":
                torch.testing.assert_close(teacher.from_motion(motion), expected)
                others = s.clone()
                others[:, :, :18] += 1
                torch.testing.assert_close(teacher.observe(others), expected)

    def test_distillation_masks(self):
        decoder = Planner(48, 64)
        actions = neutral((2, 5, 4), "cpu")
        actions[..., 2] = 3
        h = torch.randn(2, 5, 48)
        logits, _, valid = decoder.training_logits(h, actions)
        soft = [x.detach().requires_grad_() for x in logits]
        ref = decoder.loss(h, actions, teacher_logits=soft)
        self.assertEqual(ref[2].item(), 0.)
        ref.sum().backward()
        self.assertTrue(all(x.grad is None for x in soft))
        mutated = [x.masked_fill(~valid.flatten(0, 1)[..., None], -12) for x in soft]
        torch.testing.assert_close(ref, decoder.loss(h, actions, teacher_logits=mutated))

    @torch.no_grad()
    def test_structured_stream(self):
        state = torch.randn(2, 14, 108)
        state[..., -1] = torch.tensor([0., 4.])[:,None]
        for mode in ("motion", "ego", "scene"):
            net = Teacher(mode, chunk=True).eval()
            history = History(net, 2, torch.float32)
            expected = net.observe(state)
            expected[:1, 5:] = net.observe(state[:1, 5:])
            actual = torch.stack([history.step(s, torch.tensor([i==5, False]))
                                  for i,s in enumerate(state.unbind(1))], 1)
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
            self.assertEqual(net.chunk.predict(actual).shape, (2,14,4,11))
            for _ in range(54):
                history.step(state[:,0], torch.tensor([False,False]))
            fresh = history.step(state[:,0], torch.tensor([True,True]))
            torch.testing.assert_close(fresh, expected[:,0], atol=2e-5, rtol=2e-5)

    @torch.no_grad()
    def test_player_attention(self):
        state = torch.randn(2, 8, 108)
        state[..., -1] = 0
        players = state[..., :90].unflatten(-1,(10,9))
        players[..., 7] = 100
        players[0, :, 1:, 7] = 0
        model = Teacher("scene", chunk=True, players=True)
        h = model.observe(state)
        self.assertTrue(h.isfinite().all())
        players[0, :, 1:, :6] += 100
        players[1, :, 1:] = players[1, :, 1:].flip(1)
        torch.testing.assert_close(model.observe(state), h, atol=1e-5, rtol=1e-5)
        stream = History(model, 2, torch.float32)
        seq = torch.stack([stream.step(s, torch.tensor([i==0,i==0]))
                           for i,s in enumerate(state.unbind(1))], 1)
        torch.testing.assert_close(seq, h, atol=2e-5, rtol=2e-5)

    def test_partial_terminal_controls(self):
        h = torch.randn(2, 6, 48, requires_grad=True)
        actions = neutral((2,6,4), "cpu")
        mouse = torch.randn(2,6,4,2)
        live = (torch.arange(24) < torch.tensor([[7],[13]])).view(2,6,4)
        edit = actions.clone()
        edit[~live] = 1
        chunk, plan = Chunk(48), Planner(48,64)
        loss = chunk.loss(h, mouse, actions, live)
        other = chunk.loss(h, mouse.masked_fill(~live[...,None], 42.), edit, live)
        torch.testing.assert_close(other, loss)
        seq = plan.loss(h, actions, live=live)
        torch.testing.assert_close(seq, plan.loss(h, edit, live=live))
        (loss+seq.sum()).backward()
        self.assertTrue(h.grad.isfinite().all())
        self.assertEqual(h.grad[~live.any(-1)].count_nonzero(), 0)

    def test_recovery_causality(self):
        x = torch.randint(0, 256, (6, 240, 320, 3), dtype=torch.uint8)
        grid = Motion("cpu", 2, grid=True)
        flow = grid.clip(x)
        torch.testing.assert_close(flow[:, -8:], Motion("cpu").clip(x))
        for i, frame in enumerate(x):
            live = grid.live(frame.expand(2, -1, -1, -1), torch.tensor([i == 0, i in (0, 3)]))
            torch.testing.assert_close(live[0, 0], flow[i])
            torch.testing.assert_close(live[1, 0], flow[0 if i == 3 else i])
        self.assertEqual(flow[0].count_nonzero(), 0)
        model = Recovery(flow[None])
        x[4:] = 0
        a, b = model(flow[None]), model(grid.clip(x)[None])
        torch.testing.assert_close(a[:, :4], b[:, :4])

    def test_plan_windows(self):
        x = neutral((2, 6, 4), "cpu")
        x[..., 0] = torch.arange(24).reshape(6,4)
        x[1, ..., 0] += 1
        before, target, valid = windows(x)
        self.assertEqual(valid[0].sum(-1).tolist(), [16,16,16,12,8,4])
        torch.testing.assert_close(before[:, 0, 0], neutral((2,), "cpu"))
        torch.testing.assert_close(before[:, 1:, 0], x[:, :-1, 3])
        torch.testing.assert_close(before[:, :, 1:], target[:, :, :-1])
        torch.testing.assert_close(target[:, :, :4], x)
        self.assertEqual(target[1, 1, :, 0].tolist(), list(range(5,21)))

    def test_planner_gradients(self):
        model = PlanPolicy(self.model.c)
        targets = labels(torch.randn(2, 5, 4, 2), torch.rand(2, 5, 4, 11) < .3)
        losses = model(*self.inputs(5), targets)
        self.assertEqual(losses.shape, (5,))
        losses.sum().backward()
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()))

    @torch.no_grad()
    def test_planner_causality_and_prefix(self):
        planner = Planner(48, 64).eval()
        h = torch.randn(2,48)
        last = neutral((2,), "cpu")
        plan = planner.generate(h, last, last[:,None,:][:,:0])
        given = planner.generate(h, last, plan[:, :8])
        torch.testing.assert_close(given, plan)
        inp = torch.cat((last[:, None], plan[:, :-1]), 1)
        parallel = planner.hidden(planner.context(h), inp)
        torch.testing.assert_close(planner.heads(parallel), plan)
        inp[:, 7:, :2] = 32
        other = planner.hidden(planner.context(h), inp)
        torch.testing.assert_close(parallel[:, :7], other[:, :7])
        self.assertFalse(torch.equal(parallel[:, 7:], other[:, 7:]))
        for stride in (2,4):
            queue = Queue(2,8,"cpu",stride)
            torch.testing.assert_close(queue.advance(plan), plan[:, :stride])
            prev, committed = queue.inputs(torch.tensor([False, True]))
            torch.testing.assert_close(prev[0], plan[0, stride-1])
            torch.testing.assert_close(committed[0], plan[0, stride:stride+8])
            torch.testing.assert_close(committed[1], neutral((8,), "cpu"))
            torch.testing.assert_close(planner.generate(h, prev, committed)[:, :8], committed)

    def test_controls(self):
        x = neutral((2, 2), "cpu")
        x[:, :, :2] = torch.tensor([13, 22])
        x[:, :, 4] = 1
        native = controls(x, True)
        held = controls(x, False)
        torch.testing.assert_close(held[..., :2].sum(1), native[..., :2].sum(1))
        self.assertTrue(held[..., 4].all())

    @torch.no_grad()
    def test_partial_reset_wrap(self):
        x = self.inputs(38)
        full = self.model(*x)
        fresh = self.model(*(v[:1, 7:] for v in x))
        cache = self.model.new_cache(2)
        address = cache[0].data_ptr()
        outputs = []
        for i in range(38):
            reset = torch.tensor([i == 7, False])
            outputs.append(self.model(*(v[:, i:i+1] for v in x), cache=cache, reset=reset))
        for k, expected in enumerate(full):
            out = torch.cat([y[k] for y in outputs], 1)
            torch.testing.assert_close(out[1], expected[1], atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(out[:1, :7], expected[:1, :7], atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(out[:1, 7:], fresh[k], atol=2e-5, rtol=2e-5)
        self.assertEqual(address, cache[0].data_ptr())

    def test_causal(self):
        patches, audio, present = self.inputs(3)
        present[:, 0] = False
        dx = torch.zeros(2, 3, 2, dtype=torch.long)
        first = self.model(patches, audio, present, dx)
        audio[:, 0] += 100
        patches[:, 2] += torch.randn_like(patches[:, 2])
        audio[:, 2] -= 50
        dx[:, 2] = 4
        for a, b in zip(first, self.model(patches, audio, present, dx)):
            torch.testing.assert_close(a[:, :2], b[:, :2])
        wav = np.arange(6000).reshape(2, -1)
        past, ok = audio_window(wav, 24000, 2, 1500)
        self.assertTrue(ok)
        self.assertEqual(past[0, -1], 1499)
        self.assertFalse(audio_window(wav, 24000, 1, 1500)[1])

    def test_likelihood(self):
        x = self.inputs(3)
        actions, lp = self.model(*x, sample=True)
        replay = self.model(*x, dx=actions[0])
        torch.testing.assert_close(log_prob(replay, actions), lp)
        indices = torch.arange(33)
        torch.testing.assert_close(bins(degrees(indices)), indices)
        keys = torch.ones(2, 3, 2, 11, dtype=torch.bool)
        losses = bc_loss(replay, labels(torch.zeros(2, 3, 2, 2), keys))
        self.assertEqual(losses[2:4].sum().item(), 0)
        losses.sum().backward()
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in self.model.parameters()))

    def test_mouse_weight(self):
        x = self.inputs(3)
        outputs = self.model(*x)
        actions = labels(torch.zeros(2, 3, 2, 2), torch.zeros(2, 3, 2, 11, dtype=torch.bool))
        actions[0][:, :, 1] = 18
        losses = bc_loss(outputs, actions, .05)
        torch.testing.assert_close(losses[1:], bc_loss(outputs, actions)[1:])
        nll = -outputs[0].log_softmax(-1)
        expected = (.05*nll[:, :, 0, 16].mean() + nll[:, :, 1, 18].mean()) / 1.05
        torch.testing.assert_close(losses[0], expected)

    def test_mouse_distributions(self):
        x = self.inputs(3)
        p = gated(torch.randn(16, 19)).exp()
        torch.testing.assert_close(p.sum(-1), torch.ones(16))
        logits = torch.full((2, 33), -100.)
        logits[0, 16:19] = torch.tensor([.4, .25, .35]).log()
        logits[1] = logits[0].flip(0)
        for rule, expected in zip(DECODERS, ([16,16], [17,15], [18,14]), strict=True):
            self.assertEqual(decode(logits, rule).tolist(), expected)
        for head in HEADS:
            model = Policy(replace(self.model.c, mouse_head=head, motion=True))
            cue = torch.randn(2, 3, 8)
            actions, lp = model(*x, motion=cue, sample=True)
            teacher = model(*x, motion=cue, dx=actions[0])
            torch.testing.assert_close(log_prob(teacher, actions), lp)
            for rule in DECODERS:
                lx, ly, *_ = model(*x, motion=cue, decoder=rule)
                chosen = decode(lx, rule)
                torch.testing.assert_close(ly, model(*x, motion=cue, dx=chosen)[1])
            if head == "joint":
                h = model.observe(*x, motion=cue)
                j = model.head(h).unflatten(-1, (2,-1))[..., :1089]
                expected = j.log_softmax(-1).unflatten(-1, (33,33))
                torch.testing.assert_close(expected.logsumexp(-1), lx.log_softmax(-1))
                row = expected.gather(-2, chosen[..., None, None].expand(*chosen.shape, 1, 33))
                torch.testing.assert_close(row.squeeze(-2).log_softmax(-1), ly.log_softmax(-1))
            bc_loss(teacher, actions).sum().backward()
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()))

    def test_causal_screen_motion(self):
        image = torch.randint(0, 256, (240, 320, 3), dtype=torch.uint8)
        rgb = torch.stack([image.roll((i, -3*i), (0,1)) for i in range(5)])
        flow = Motion("cpu", batch=2)
        batch = flow.clip(rgb)
        self.assertFalse(batch[0].any())
        torch.testing.assert_close(batch[1:, :2].expm1(), torch.tensor([[3., 1.]]).expand(4,2),
                                   atol=.01, rtol=0)
        torch.testing.assert_close(flow.clip(rgb[:3]), batch[:3])
        for i, frame in enumerate(rgb):
            fresh = torch.tensor([i == 0, i in (0, 2)])
            live = flow.live(frame.expand(2, -1, -1, -1), fresh)
            torch.testing.assert_close(live[0, 0], batch[i])
            torch.testing.assert_close(live[1, 0], batch[0 if i == 2 else i])

    @torch.no_grad()
    def test_mouse_evaluation(self):
        x = self.inputs(8)[0]
        mouse = torch.zeros(2, 8, 2, 2)
        mouse[:, 1:, :, 0] = 2.
        keys = torch.zeros(2, 8, 2, 11, dtype=torch.bool)
        plus, minus = labels(mouse, keys), labels(-mouse, keys)
        for head in HEADS:
            p = Policy(replace(self.model.c, mouse_head=head)).eval()
            preds = dict(mouse_predictions(p, x, plus, None))
            changed = dict(mouse_predictions(p, x, minus, None))
            for rule in DECODERS:
                # The NLL is the only result that may change when labels change.
                torch.testing.assert_close(preds[rule][:5], changed[rule][:5])
        null = labels(mouse*0, keys)
        scores = mouse_metrics(null, mouse, torch.zeros(2, 8, 2))
        self.assertEqual(scores["raw_mae"], 1.)
        self.assertEqual(scores["drift_250ms"], 8.)
        self.assertEqual(scores["turn_sign"], 0.)

    def test_replay_labels(self):
        a = np.zeros((1, 5, 1, 2), np.float32)
        a[0, :, 0, 0] = [179, -179, -177, -176, -174]
        k = np.array([16, 1, 2, 4, 8])[None, :, None]
        alive = np.ones_like(k, bool)
        mouse, buttons, valid = targets(a, np.zeros_like(a), k, alive)
        np.testing.assert_array_equal(buttons[0, 0], [3, 12])
        np.testing.assert_allclose(mouse[0, 0, :, 0], [-4, -3])
        self.assertTrue(valid.all())
        alive[:, 3] = False
        self.assertFalse(targets(a, np.zeros_like(a), k, alive)[2][0, 0, 1])

    @torch.no_grad()
    def test_history(self):
        x, audio, present = self.inputs(8)
        p = Policy(Config(width=48, layers=2, heads=6, kv=2, ff=96,
                          context=3, patches=12, feature_dim=24, history=True)).eval()
        actions = labels(torch.randn(2, 8, 2, 2), torch.rand(2, 8, 2, 11) < .3)
        h = previous_actions(actions)
        self.assertFalse(h[:, 0].any())
        self.assertFalse(previous_actions(actions, 1.).any())
        torch.testing.assert_close(h[:, 1:], action_features(actions)[:, :-1])
        first = p(x, audio, present, history=h)
        actions[-1][:, 3:] = ~actions[-1][:, 3:]
        second = p(x, audio, present, history=previous_actions(actions))
        for a, b in zip(first, second):
            torch.testing.assert_close(a[:, :4], b[:, :4])
        cache = p.new_cache(2)
        for t in range(8):
            pred = p(x[:, t:t+1], audio[:, t:t+1], present[:, t:t+1],
                     cache=cache, history=h[:, t:t+1], reset=torch.tensor([t == 4, False]))
            if t == 4:
                fresh = p(x[:1, 4:5], audio[:1, 4:5], present[:1, 4:5], history=h[:1, :1])
                for a, b in zip(pred, fresh):
                    torch.testing.assert_close(a[:1], b, atol=2e-5, rtol=2e-5)
            for a, b in zip(pred, first):
                torch.testing.assert_close(a[1], b[1, t:t+1], atol=2e-5, rtol=2e-5)
        # Self-fed results cannot depend on the human labels.
        a = predict(p, x, actions, "self")
        b = predict(p, x, None, "self")
        for y, z in zip(a, b):
            torch.testing.assert_close(y, z)

    def test_shards_and_resume(self):
        full = Permutations(31, 5).take(0, 96)
        for rank in range(4):
            order = Permutations(31, 5)
            for i in range(8):
                start = 3 * (4*i+rank)
                np.testing.assert_array_equal(order.take(start, 3), full[start:start+3])
        np.testing.assert_array_equal(Permutations(31, 5).take(61, 10), full[61:71])
        self.assertEqual(len(set(full[:31])), 31)

    def test_mixed_matches_scene_batch(self):
        rng = np.random.default_rng(42)
        demos = []
        expected = []
        for i in range(2):
            demo = Replay.__new__(Replay)
            demo.sha = str(i)
            demo.tick = np.arange(64) * 4
            demo.round = np.ones(64)
            demo.ids = np.tile(np.arange(10), (64, 1))
            demo.valid = np.ones((64, 10, 2), dtype=bool)
            demo.state = rng.normal(size=(64, 107)).astype(np.float32)
            demo.mouse = rng.normal(size=(64, 10, 2, 2)).astype(np.float32)
            demo.buttons = rng.integers(0, 2**18, size=(64, 10, 2), dtype=np.uint64)
            demos.append(demo)
            expected.append(scene_batch(demo, demo.windows(64), 64)[0])
        with TemporaryDirectory() as tmp, patch("model6.mixed.load_split", return_value=demos):
            (Path(tmp) / "manifest.json").write_text("{}")
            batch = Mixed(Path(tmp), None, 20, 0, 42, 0, 1)
            order = batch.scene_idx.take(0, 20)
            states, rgb, mouse, keys = batch.get(0)
            self.assertIsNone(rgb)
            for value, index in ((states, 0), (mouse, 3), (keys, 4)):
                torch.testing.assert_close(value, torch.cat([x[index] for x in expected])[order])

            batch.real = 2
            batch.video_idx = Permutations(5, 43)
            batch.video = type("Clips", (), {})()
            tags = np.arange(5, dtype=np.float32)
            batch.video.states = np.broadcast_to(tags[:, None, None], (5, 64, 108))
            batch.video.rgb = tags
            batch.video.mouse = np.broadcast_to(tags[:, None, None, None], (5, 64, 2, 2))
            batch.video.keys = np.zeros((5, 64, 2, 11), dtype=bool)
            synthetic, rgb, mouse, keys = batch.get(1)
            combined, pixels, moves, flags = batch.get(1, include_video_states=True)
            torch.testing.assert_close(combined[:-2], synthetic)
            torch.testing.assert_close(combined[-2:, 0, 0], rgb)
            torch.testing.assert_close(combined[-2:, 0, 0], moves[-2:, 0, 0, 0])
            torch.testing.assert_close((pixels, moves, flags), (rgb, mouse, keys))
            torch.testing.assert_close(batch.get(1, state_only=True), (combined, None, mouse, keys))

    def test_transition_metric(self):
        actions = labels(torch.zeros(1, 3, 2, 2), torch.zeros(1, 3, 2, 11, dtype=torch.bool))
        actions[2][:, 1:, 1] = 1
        score = metrics(actions, actions)
        self.assertEqual(score["slots"], 4)
        self.assertEqual(score["changes"], 2)
        self.assertEqual(score["transition"], 1.)
        self.assertEqual(score["repeat_baseline"], .5)
        self.assertEqual(score["run_ms"], 31.25)
        self.assertIsNone(score["button_micro_f1"])
        self.assertIsNone(score["x_nonzero"])

    def test_split(self):
        ids = dict(train=list("abcde"), val=["f"])
        groups = dict(zip("abcdef", "aabcdd"))
        split = partition(ids, groups)
        self.assertEqual(split["a"], split["b"])
        self.assertEqual(split["e"], "quarantine")
        self.assertEqual(split["f"], "test")
        with self.assertRaises(ValueError):
            partition(dict(train=["a"], val=["a"]), {"a": "x"})

    def test_new_holdout_recheck(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "manifest.json").write_text(json.dumps({"sha": "demo-revision"}))
            (root / "catalog.csv").write_text(
                "sha256,map_hint,part,url,cs10k_split\n"
                "a,de_dust2,,d/1/a.dem,train\nb,de_dust2,,d/2/b.dem,val\nc,de_dust2,,d/3/c.dem,test\n")
            scenes = root / "scenes"
            scenes.mkdir()
            def add(name, offset):
                np.savez(scenes / f"{name}-v{SCHEMA}-fixture.npz", schema=SCHEMA, map="de_dust2",
                         source_sha256=name, tick=np.arange(64)*4, round=np.ones(64),
                         steamid=np.tile(np.arange(10)+offset, (64, 1)), valid=np.ones((64, 10, 2), bool),
                         mouse=np.zeros((64, 10, 2, 2)), buttons=np.zeros((64, 10, 2), np.uint64),
                         players=np.zeros((64, 10, 9)), smoke=np.zeros((64, 4, 4)))
            add("a", 0)
            add("b", 10)
            with patch("model6.subset.training_groups", return_value={}), patch("model6.subset.is_training", return_value=True):
                args = (root, root, root / "subset", 1, 1)
                freeze(*args)
                freeze(*args, check=True)
                add("c", 0)
                with self.assertRaisesRegex(ValueError, "0 eligible train"):
                    freeze(*args, check=True)

    def test_alignment_sign_and_offset(self):
        rng = np.random.default_rng(42)
        image = rng.normal(size=(144, 192))
        shifts = rng.integers(-4, 5, size=(100, 2))
        seq = [image]
        for x, y in shifts:
            seq.append(np.roll(seq[-1], (y, -x), (0, 1)))
        measured, _ = flow(np.stack(seq))
        labels = rng.normal(size=(100, len(LAGS), 2))
        labels[:, 5] = shifts
        np.testing.assert_array_equal(LAGS[correlations(measured, labels).argmax(0)], [-3, -3])
        np.testing.assert_allclose(measured, shifts, atol=.1)


if __name__ == "__main__":
    unittest.main()
