import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from .rl_squad67_cache import observe,partitions,lanes
from .rl_squad67_index import clips
from .squad66 import Live66
from .squad67 import TeamPolicy,team_cost,imitation,FUTURE
from .squad67_data import Reader,order
from .student_model import Student


class FullTeamTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(67)
        self.net = TeamPolicy()
        self.x = torch.randn(2,5,32,519)
        self.live = torch.ones(2,5,32,dtype=torch.bool)
        self.live[0,2:,13:] = False
        self.live[1,:,24:] = False

    def test_simulator_mode_and_event_logged_separately(self):
        from .rl_squad67 import report
        with TemporaryDirectory() as dirname, patch('torch.distributed.get_rank',return_value=0):
            root = Path(dirname)
            report(root,'eval',kind='dm',stage='bc')
            row = json.loads((root/'events.jsonl').read_text())
            self.assertEqual((row['event'],row['kind'],row['stage']),('eval','dm','bc'))

    @torch.no_grad()
    def test_stream_and_causality(self):
        self.net.eval()
        self.net.guide.weight.normal_(std=.1)
        fresh = torch.zeros_like(self.live)
        fresh[0,0,9] = True
        p,v,_ = self.net(self.x,self.live,fresh)
        stream = Live66(self.net,2)
        for t in range(32):
            a,b = stream(self.x[:,:,t].flatten(0,1),self.live[:,:,t].flatten(),fresh[:,:,t].flatten())
            torch.testing.assert_close(a,p[:,:,t].flatten(0,1),atol=2e-5,rtol=2e-5)
        y = self.x.clone()
        y[:,:,18:] *= -1
        y[~self.live] *= -1
        q = self.net(y,self.live,fresh)[0]
        self.assertTrue(torch.equal(q[:,:,:18][self.live[:,:,:18]],p[:,:,:18][self.live[:,:,:18]]))

    def test_losses(self):
        pose = torch.randn(2,5,32+FUTURE,9)
        pose[...,7] = 100
        action = torch.zeros(2,5,32,4,11)
        loss,stats = imitation(self.net,(self.x,pose,action,self.live,self.live))
        self.assertTrue(torch.isfinite(stats).all())
        loss.backward()
        for layer in (self.net.near,self.net.guide,self.net.choose,self.net.routes,self.net.planner.layers[0].qkv):
            self.assertGreater(layer.weight.grad.norm().item(),0.)
        self.assertFalse([key for key,v in self.net.named_parameters() if v.grad is None])

    def test_team_mode_cannot_select_per_player(self):
        logits = torch.tensor([[[0.,0.,1.]]])
        target = torch.zeros(1,2,1,3,2)
        valid = torch.ones(1,2,1,3,dtype=torch.bool)
        paths = torch.ones(1,2,1,3,3,2)
        paths[:,0,:,0] = 0.
        paths[:,1,:,1] = 0.
        paths[:,:,:,2] = .3
        error,ce,acc = team_cost(logits,paths,target,valid)
        self.assertGreater(error.item(),0.)
        self.assertEqual(acc.item(),1.)
        self.assertTrue(all(v.item()==0 for v in team_cost(logits,paths,target,~valid)))

    @torch.no_grad()
    def test_packed_roll(self):
        from dataclasses import replace
        net = Student(1).eval()
        net.c = replace(net.c,context=16)
        p = torch.randn(64,300,384)
        f = torch.randn(64,440)
        t = torch.cat((torch.arange(49),torch.arange(15)))
        f[t==0] = 0
        cache = torch.zeros(8,2,1,2,188,64)
        actual = torch.cat([observe(net,a,b,c,cache) for a,b,c in zip(p.chunk(2),f.chunk(2),t.chunk(2))])
        ref = torch.cat([net.observe(p[None,a:b],None,None,motion=f[None,a:b])[0] for a,b in [(0,49),(49,64)]])
        torch.testing.assert_close(actual,ref,atol=1e-5,rtol=1e-5)

    def test_index_and_padding(self):
        p = np.zeros((50,10,9),np.float32)
        p[:,:5,6],p[:,5:,6],p[...,7] = 2,3,100
        p[7:20,1,7] = 0
        ok = p[...,7]>0
        ok[31:40,3] = 0
        parts = list(clips(np.arange(50)*4,np.arange(50)//32,np.zeros((50,10)),p,ok))
        rows = [dict(sha='dummy',clips=parts,frames=int(ok.sum()))]
        self.assertEqual(sum(row[-1] for row in parts),int(ok.sum()))
        self.assertTrue(all(a<20<=hi or a>=20 for a,b,hi,s,n in parts))
        reader = Reader()
        reader.cache['dummy'] = dict(features=torch.ones(50,10,519),pose=torch.from_numpy(p),
                                     action=torch.randn(50,10,4,11),valid=torch.from_numpy(ok))
        for batch in order(rows,671):
            x,pos,act,valid,live = reader.batch(batch,pin=False)
            for i,(_, (a,b,hi,s,n)) in enumerate(batch):
                self.assertEqual(valid[i].sum(),n)
                self.assertFalse(live[i,:,b-a:].any())
                self.assertFalse(pos[i,:,hi-a:].any())

    def test_waves_are_disjoint(self):
        rows = [dict(sha=str(j),map=j%7,split='train',frames=100+j) for j in range(1000)]
        ids = [r['sha'] for wave in partitions(rows) for lane in lanes(wave) for r in lane]
        self.assertEqual(len(set(ids)),len(rows))
        self.assertEqual(len(ids),len(rows))
