import unittest

import numpy as np
import torch

from .squad69 import Model, Read, temporal_mask, spatial_loss, grid


class PlanFollowTest(unittest.TestCase):
    def test_issue_frame_and_life_boundary(self):
        from .squad69_plan_follow import forecasts, score
        # Facing north, walking east at 160 units/s. The first player respawns
        # exactly on a 2 s endpoint, and the second sees an enemy at that time.
        tr = torch.zeros(1, 5, 320, 18)
        tr[..., 0] = torch.arange(320)*10
        tr[..., 3] = 90
        tr[..., 12] = 4
        tr[:, :, 0, 17] = 1
        tr[:, 0, 31, 11] = tr[:, 0, 32, 17] = tr[:, 1, 32, 7] = 1
        tr[:, 0, 32:, 0] -= 2000
        z = torch.zeros(1, 5, 40, 158)
        z[..., 147] = 320/280  # Rightward displacement at two seconds.
        d = forecasts(z, tr)
        self.assertFalse(d['ok'][0, 0, 0, 3])
        self.assertTrue(d['ok'][0, 0, 4, 3])
        self.assertFalse(d['quiet'][0, 1, 0, 3])
        self.assertFalse(d['ok'][0, 1, 36, 3])
        row = score(d)['2.0']
        self.assertEqual(row['n'], 5*36-4)
        self.assertLess(row['error'], .001)
        self.assertEqual(row['heading45_off_axis'], 1.)
        self.assertEqual(row['facing45_moving'], 0.)
        self.assertAlmostEqual(row['forward_at_predicted_distance_error'], 320*2**.5, places=3)


class VisualTest(unittest.TestCase):
    def test_setup2_optimizer(self):
        import copy
        from .squad69_optim import Hybrid,recipe
        cfg = recipe('D',48816)
        net = torch.nn.Sequential(torch.nn.Linear(8,12),torch.nn.LayerNorm(12))
        opt = Hybrid(net,cfg)
        old = copy.deepcopy(net.state_dict())
        for p in net.parameters():
            p.grad = torch.zeros_like(p)
        opt.step(cfg['peak'])
        torch.testing.assert_close(net.state_dict(),old)
        for p in net.parameters():
            p.grad = torch.randn_like(p)
        opt.step(cfg['peak'])
        second = copy.deepcopy(net)
        again = Hybrid(second,cfg)
        again.load_state_dict(copy.deepcopy(opt.state_dict()))
        for p,q in zip(net.parameters(),second.parameters()):
            p.grad = q.grad = torch.randn_like(p)
        again.step(cfg['peak']*.5)
        opt.step(cfg['peak']*.5)
        torch.testing.assert_close(net.state_dict(),second.state_dict())
        self.assertAlmostEqual(1/(cfg['peak']*cfg['wd']*48816),.27)

    def test_sweep_choice(self):
        from .squad69_sweep import choose_best
        rows = [dict(arm=k,score=s,kd=v,damage_min=12.,plan_hash=1,starts=1)
                for k,s,v in zip('ABCD',[.801,.8,.82,.83],[.4,.2,.9,.8])]
        self.assertEqual(choose_best(rows),'A')
        rows[0]['starts'] = 2
        with self.assertRaises(ValueError):
            choose_best(rows)

    def test_wsd(self):
        from .squad69_optim import warmup,cooldown,recipe
        self.assertAlmostEqual(warmup(1,0),.1)
        self.assertEqual(warmup(1,5),1.)
        self.assertAlmostEqual(cooldown(1,0),1.)
        self.assertAlmostEqual(cooldown(1,.25),33/65)
        self.assertAlmostEqual(cooldown(1,1),1/65)
        self.assertEqual(recipe('A',48816)['wd'],recipe('D',48816)['wd'])

    def test_planner_head_split(self):
        from .squad66 import TeamMemory
        net = TeamMemory(width=128,heads=16,layers=2)
        live = torch.ones(1,5,4,dtype=torch.bool)
        x = torch.randn(1,5,4,128)
        y = net(x,live,~live,True)
        batched = x.clone()
        batched[:,:,-1] += torch.randn_like(batched[:,:,-1])
        torch.testing.assert_close(net(batched,live,~live,True)[:,:,:-1],y[:,:,:-1])
        with torch.no_grad():
            cache = net.cache(1)
            actual = torch.cat([net(x[:,:,i:i+1],live[:,:,:1],~live[:,:,:1],True,cache,i)
                                for i in range(4)],2)
        torch.testing.assert_close(actual,y,atol=2e-5,rtol=2e-5)

    def test_tiled_replay(self):
        from .squad69_long import visual
        torch.manual_seed(6901)
        net = Model('G')
        live = torch.zeros(1,5,40,dtype=torch.bool)
        live[:,0] = True
        live[:,1,:8] = True
        fresh = torch.zeros_like(live)
        fresh[:,:,0] = True
        idx = live.flatten().nonzero().flatten()
        inputs = (torch.randint(256,(48,240,320,3),dtype=torch.uint8),torch.randn(48,300,384),
                  torch.randn(48,440),fresh.flatten()[idx],idx,live,fresh)
        def backward(tile):
            net.zero_grad(set_to_none=True)
            p = visual(net,inputs,tile)[0]
            p[live].square().mean().backward()
            return p.detach(),net.image.fuse.weight.grad.clone()
        torch.testing.assert_close(backward(32),backward(48),atol=2e-5,rtol=2e-5)

    def test_mouse_bins(self):
        from .squad69_long import mouse_weights
        turns = torch.zeros(5,4,2)
        turns[:,0,0] = torch.tensor([1,3,7,17,50])
        valid = torch.ones(5,4,dtype=torch.bool)
        valid[-1,0] = False
        self.assertEqual(mouse_weights(turns,valid).tolist(),[1.,1.5,2.,2.5,1.])

    def test_short_round_and_reset(self):
        from .squad69_style import windows
        x = torch.zeros(2,64,5)
        mask = torch.ones(2,64,dtype=torch.bool)
        cuts = ~mask
        cuts[1,8] = True
        args = (x,x[...,:2],~mask,mask,cuts,torch.arange(2))
        idx,good,count = windows(*args,64)
        self.assertEqual(count.sum(),0)
        self.assertEqual(idx.numel(),0)
        _,good,count = windows(*args,8)
        self.assertEqual(good.sum(),13)
        self.assertEqual(count.sum(),4*13)

    def test_death_only_ends_personal_rewards(self):
        from .squad69_ppo import returns
        x = torch.zeros(1,5,4,19)
        x[...,12] = 4
        x[0,0,1,11] = 1
        x[0,0,3,10] = 1
        x[0,:,3,14] = 1
        v = torch.zeros(1,5,4,2)
        own,shared,_ = returns(x,v,v[...,0],'tdm')
        self.assertAlmostEqual(own[0,0,1].item(),-.325)
        self.assertGreater(shared[0,1],0.)
        own,shared,_ = returns(x,v,v[...,0],'round')
        self.assertAlmostEqual(shared[0,3].item(),2.2)
        self.assertEqual(own.abs().sum(),0.)

    def test_curriculum(self):
        from .squad69_ppo import choose,BUDGET,M
        counts = [{m:0 for m in stage} for stage in BUDGET]
        self.assertEqual(choose(counts),(0,'ffa'))
        counts[0]['ffa'] = 20*M+42
        self.assertEqual(choose(counts),(1,'tdm'))
        counts[1]['tdm'] = 10*M
        counts[2] = dict(round=6*M,tdm=4*M,ffa=2*M)
        self.assertEqual(choose(counts),(2,'ffa'))
        self.assertIsNone(choose(BUDGET))

    def test_signed_turn_progress(self):
        from .squad69_eval import turn_summary
        goal = torch.tensor([[10.,0.],[0.,10.],[10.,0.]])
        predicted = torch.tensor([[5.,0.],[0.,-2.],[10.,0.]])
        stats = turn_summary(goal,predicted,torch.tensor([True,True,False]))['medium']
        self.assertAlmostEqual(stats['direction'],.5)
        self.assertAlmostEqual(stats['fraction'],.15)

    def test_contacts_do_not_bridge_lives(self):
        from .squad69_report import contact_stats
        trace = np.zeros((1,1,4,18))
        trace[...,12] = 4
        trace[...,3] = [179,-179,11,15]
        trace[...,7] = [1,1,0,0]
        trace[...,17] = [1,0,1,0]
        angles = np.zeros((1,1,4,2,2))
        angles[...,0] = np.array([2,100,4,0])[:,None]
        stats = contact_stats(trace,angles)
        self.assertEqual(stats['visible_turn'],32.)
        self.assertEqual(stats['other_turn'],64.)
        self.assertEqual(stats['decoded'],48.)

    def test_short_trunk_control(self):
        torch.manual_seed(6901)
        original = Model('E')
        torch.manual_seed(6901)
        short = Model('G')
        self.assertEqual(len(short.trunk.blocks),2)
        self.assertEqual(short.trunk.new_cache(1)[0].shape[0],2)
        weights = original.state_dict()
        for key,tensor in short.state_dict().items():
            self.assertTrue(torch.equal(tensor,weights[key]),key)

    def test_sliding_causal(self):
        fresh = torch.zeros(2,32,dtype=torch.bool)
        fresh[:,0] = True
        fresh[0,20] = True
        mask,age = temporal_mask(fresh,16)
        self.assertEqual(age[:,22].tolist(),[2,22])
        self.assertEqual(mask[:,0,22*4+3].sum(-1).tolist(),[12,64])
        self.assertFalse(mask.triu(1).any())
        self.assertFalse(mask[0,0,20*4:,:80].any())

    def test_no_targets(self):
        from types import SimpleNamespace
        image = SimpleNamespace(centers=grid(8),stride=8)
        out = torch.zeros(2,1200,4,requires_grad=True)
        loss = spatial_loss(image,out,torch.zeros(2,5,4))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(out.grad[...,0].min(),0.)
        self.assertEqual(out.grad[...,1:].abs().max(),0.)

    def test_direct_path(self):
        read = Read()
        x = torch.randn(2,1200,64,requires_grad=True)
        h = torch.randn(2,512,requires_grad=True)
        y = torch.randn(2,1200,4,requires_grad=True)
        read(h,x,y).square().mean().backward()
        for v in (x,h,y):
            self.assertGreater(v.grad.norm(),0.)

    @torch.no_grad()
    def test_temporal_agreement(self):
        torch.manual_seed(69)
        model = Model('A').eval()
        t = 20
        fresh = torch.zeros(2,t,dtype=torch.bool)
        fresh[:,0] = True
        fresh[1,11] = True
        dummy = torch.empty(2,t,0)
        patches = torch.randn(2,t,300,384)
        flow = torch.randn(2,t,440)
        data = (dummy,patches,flow,fresh)
        output = model.features(*data)[0]
        cache = model.trunk.new_cache(2)
        actual = torch.cat([model.features(*(v[:,i:i+1] for v in data),cache)[0] for i in range(t)],1)
        torch.testing.assert_close(output,actual,atol=2e-5,rtol=2e-5)
        patches[:,15:] *= -1
        other = model.features(*data)[0]
        torch.testing.assert_close(output[:,:15],other[:,:15])
