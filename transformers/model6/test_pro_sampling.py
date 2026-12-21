import unittest
import numpy as np

import torch

from . import pro_ppo as p
from .pro_sampling import MovementSampler, SAMPLERS, sticky_logits
from .pro_temperature_report import active_holds, key_histogram, per_world, metrics


class Sampling(unittest.TestCase):
    def test_rollout_matches_replay_and_original_sticky_draw(self):
        rng=torch.Generator().manual_seed(19)
        p1,p2=(torch.Generator().manual_seed(129) for _ in range(2))
        x=torch.randn(5,12,4,15,generator=rng)
        t=torch.zeros(5,12,19)
        t[...,12]=4
        t[2,3:5,12]=0
        t[1,6,17]=1
        sampler=MovementSampler('sticky50',p.TRAIN)
        logits=[]
        for i in range(12):
            reset=(t[:,i,17]>0)|(t[:,i,12]==0)|(t[:,i-1,12]==0)|(i==0)
            a=p.sticky_policy(x[:,i],t[:,i-1,5:7],reset)
            raw=p.TRAIN.draw(a.split(p.CHANNELS,-1),p1)
            b=p.action_logits(x[:,i],movement_temp=1.)
            self.assertTrue(torch.equal(raw,sampler.draw(b.split(p.CHANNELS,-1),p2,reset)))
            t[:,i,5:7]=raw[:,0,2:4]*(t[:,i,12:13]>0)
            logits.append(a)
        torch.testing.assert_close(p.replay_policy(x,t),torch.stack(logits,1))

    def test_conditional_ppo_ratio_and_gradient(self):
        t=torch.zeros(1,2,19)
        t[...,12]=4
        t[:,0,5:7]=torch.tensor([1,0])
        a=torch.zeros(1,2,4,15)
        b=a.clone()
        b[0,1,0,3]=torch.tensor(2.).log()
        b.requires_grad_()
        raw=torch.zeros(1,2,4,4+p.CHANNELS[-1])
        raw[...,2]=1
        valid=torch.ones(1,2,4,dtype=torch.bool)
        delta,kl=p.ratios(p.replay_policy(b,t),p.replay_policy(a,t),raw,valid)
        # Old repeat probability 2/3. New repeat probability 3/4.
        self.assertAlmostEqual(float(delta[0,1].detach().exp()),1.125,places=5)
        self.assertAlmostEqual(float(kl[0,1].detach()),
                               (2/3)*np.log(8/9)+(1/3)*np.log(4/3),places=5)
        delta.sum().backward()
        self.assertAlmostEqual(float(b.grad[0,1,0,3]),1/6,places=5)
        self.assertEqual(float(b.grad[0,1,1:,2:8].abs().sum()),0.)

    def test_transition_is_explicit_and_resume_is_sticky(self):
        base=dict(version=2,index='fixed')
        s=dict(identity=base,step=115,pending=None,counts=[dict(ffa=3532800)],
               optimizer=dict(state={0:1}))
        self.assertEqual(p.resumed_identity(base,s,None),base)
        with self.assertRaises(ValueError):
            p.resumed_identity(base,s,116)
        after=p.resumed_identity(base,s,115)
        s.update(identity=after,step=120,counts=[dict(ffa=3686400)])
        self.assertEqual(p.resumed_identity(base,s,None),after)
        with self.assertRaises(ValueError):
            p.resumed_identity(base,s,120)
        with self.assertRaises(ValueError):
            p.resumed_identity(dict(base,index='changed'),s,None)

    def test_sighting_gap_and_respawn(self):
        x = np.zeros((1,1,160,19))
        x[...,12] = 4
        x[0,0,[0,16,33,34],7] = 1
        x[0,0,34,17] = 1
        m = metrics(per_world(x))
        self.assertEqual(m['sightings'],3)
        self.assertEqual(m['visible_pct'],2.5)

    def test_sticky_distribution(self):
        x = torch.randn(4,4,2,3,generator=torch.Generator().manual_seed(7))
        prev = torch.tensor([[0,1],[1,2],[2,0],[1,0]])[:,None]
        fresh = torch.tensor([False,False,False,True])[:,None]
        result = sticky_logits(x,prev,fresh,.7)
        p = (x/.7).softmax(-1)
        mix = .5*p + .5*torch.nn.functional.one_hot(prev,3)
        mix[-1] = p[-1]
        torch.testing.assert_close((result/.7).softmax(-1),mix)

    def test_completed_active_holds(self):
        axis = np.array([[0,1,1,1,1,0,2,2,0,1], [1,1,0,2,1,1,0,0,1,1]])
        pair = np.ones((2,9),dtype=bool)
        pair[0,6] = False  # A life boundary splits the two frames of key 2.
        keys = np.stack((axis,np.zeros_like(axis)),axis=-1)
        np.testing.assert_array_equal(active_holds(keys,pair),[4,1,2])

    def test_histogram_and_trigger_exclude_death(self):
        x=np.zeros((1,1,160,19))
        x[...,12]=4
        x[:,:,80,17]=1
        x[:,:,80:,0]=1000
        x[:,:,80:,5]=1
        x[:,:,79:81,18]=1
        x[:,:,81:,0]+=3
        np.testing.assert_array_equal(key_histogram(x),[1]+[0]*8)
        m=metrics(per_world(x))
        self.assertEqual(m['trigger_speed'],48)
        self.assertEqual(m['trigger_keys_pct'],100)
        self.assertEqual(m['trigger_stopped_pct'],0)

    def test_training_guard(self):
        with self.assertRaisesRegex(ValueError, 'evaluation-only'):
            p.collect(None,None,None,None,None,None,None,None,movement_sampler=object())

    def test_draws_and_resets(self):
        params = torch.randn(24,4,15,generator=torch.Generator().manual_seed(7)).split(p.CHANNELS,-1)
        for kind in SAMPLERS:
            left,right = [torch.Generator().manual_seed(115) for _ in range(2)]
            impl = MovementSampler(kind,p.TRAIN)
            for i in range(10):
                fresh = torch.arange(24)%2 == 0 if i in (2,7) else torch.zeros(24,dtype=torch.bool)
                a = p.TRAIN.draw(params,left)
                b = impl.draw(params,right,fresh)
                self.assertTrue(torch.equal(a[...,:2],b[...,:2]))
                self.assertTrue(torch.equal(a[...,4:],b[...,4:]))
                self.assertTrue(torch.equal(a[fresh],b[fresh]))
                if i==0 or kind=='independent':
                    self.assertTrue(torch.equal(a,b))
                self.assertTrue(torch.equal(b[:,:,2:4],b[:,:1,2:4].expand(-1,4,-1)))
            self.assertTrue(torch.equal(left.get_state(),right.get_state()))

    def test_hold_duration_per_seat(self):
        for kind in SAMPLERS:
            if kind == 'sticky50':
                # Even an arbitrarily large margin has a 50% chance of delay.
                continue
            rng = torch.Generator().manual_seed(3)
            impl = MovementSampler(kind,p.EVAL)
            out = []
            for i in range(5):
                logits = torch.zeros(3,4,15)
                logits[:,:,5] = 100
                logits[:,:,2+(1 if i==0 else 2)] = 100
                if i==0:
                    logits[1,:,2] = 300
                u = impl.draw(logits.split(p.CHANNELS,-1),rng,torch.tensor([False,False,i==2]))
                out.append(u[:,0,2].tolist())
            actual = torch.tensor(out).T.tolist()
            hold = kind in ('hold4','move4')
            self.assertEqual(actual[0],[1,1,1,1,2] if hold else [1,2,2,2,2])
            self.assertEqual(actual[1],[0,0,0,0,2] if kind=='hold4' else [0,2,2,2,2])
            self.assertEqual(actual[2],[1,1,2,2,2] if hold else [1,2,2,2,2])

    def test_sticky_response(self):
        rng = torch.Generator().manual_seed(7)
        sampler = MovementSampler('sticky50',p.EVAL)
        logits = torch.zeros(2048,4,15)
        logits[...,2] = 100
        fresh = torch.zeros(len(logits),dtype=torch.bool)
        sampler.draw(logits.split(p.CHANNELS,-1),rng,fresh)
        logits[...,3] = 200
        for expected in (.5,.75,.875):
            cmd = sampler.draw(logits.split(p.CHANNELS,-1),rng,fresh)
            self.assertAlmostEqual(cmd[:,0,2].mean().item(),expected,delta=.04)

    def test_noise_and_bias(self):
        x = torch.zeros(1024,4,15).split(p.CHANNELS,-1)
        fresh = torch.zeros(1024,dtype=torch.bool)
        for kind in ('shared4','bias2'):
            rng = torch.Generator().manual_seed(15)
            impl = MovementSampler(kind,p.EVAL)
            def axes():
                return impl.draw(x,rng,fresh)[:,0,2:4]
            first = axes()
            if kind=='shared4':
                for _ in range(3):
                    self.assertTrue(torch.equal(axes(),first))
                self.assertFalse(torch.equal(axes(),first))
            else:
                # With equal logits, the last nonzero key should repeat with
                # probability exp(2)/(exp(2)+2), a neutral one with 1/3.
                same = (axes()==first).float()
                self.assertAlmostEqual(same[first!=0].mean().item(),.787,delta=.05)
                self.assertAlmostEqual(same[first==0].mean().item(),1/3,delta=.06)

    def test_only_refresh_idle(self):
        x = torch.zeros(512,4,15).split(p.CHANNELS,-1)
        fresh = torch.zeros(512,dtype=torch.bool)
        a = MovementSampler('active4',p.EVAL)
        rng = torch.Generator().manual_seed(67)
        first = a.draw(x,rng,fresh)[:,0,2:4]
        second = a.draw(x,rng,fresh)[:,0,2:4]
        active = (first!=0).any(-1)
        self.assertTrue(torch.equal(first[active],second[active]))
        self.assertFalse(torch.equal(first[~active],second[~active]))
