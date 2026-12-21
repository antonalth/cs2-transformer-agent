import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

from . import pro_ppo as p
from .pro_monitor import Displacement,match_counts,summarize,modes,record_match,paired_matches
from .pro_progress import report as progress_report
from .pro_temperature_report import long_stops,metrics,per_world


class Changes(unittest.TestCase):
    def test_combat_camera_ignores_wrap_and_respawn(self):
        from .pro_duel_report import camera
        view=np.zeros((13,1,2))
        view[:,0,0]=(178+np.arange(13)+180)%360-180
        visible=np.zeros((13,1),bool)
        valid=np.ones_like(visible)
        cut=np.zeros_like(valid)
        visible[3]=True
        windows=camera(view,visible,valid,cut)
        np.testing.assert_array_equal(windows[:,0],[1,0])
        np.testing.assert_array_equal(windows[:,1:4],[[8,8,1],[8,8,1]])
        cut[4]=True
        self.assertEqual(len(camera(view,visible,valid,cut)),1)
        valid[7]=False
        self.assertEqual(len(camera(view,visible,valid,cut)),0)

    def test_combat_mouse_boundary_is_between_decisions(self):
        from .pro_duel_report import camera
        mouse=np.zeros((9,1,4,2))
        mouse[:,0,:,0]=np.arange(9)[:,None]
        valid=np.ones((9,1),bool)
        result=camera(np.zeros((9,1,2)),~valid,valid,~valid,mouse)
        np.testing.assert_array_equal(result[:,7:],[[1,0]])

    def test_contact_requires_same_life(self):
        from .pro_duel_metrics import aim
        trace=np.zeros((1,32,19))
        trace[0,:,12]=4
        trace[0,16:18,7]=1
        targets=np.zeros((1,32,1,8))
        targets[0,16:18,0,2]=100
        targets[0,16,0,3]=10
        def acquire():
            return aim(trace,targets,np.zeros((1,32,8)),np.zeros((1,32,3)),
                       np.zeros((1,32,4,11)))[0]['acquire_500']
        self.assertEqual(acquire(),100)
        targets[0,17,0,7]=1
        self.assertEqual(acquire(),0)
        targets[0,17,0,7]=0
        trace[0,17,17]=1
        self.assertEqual(acquire(),0)

    def test_progress_compares_each_sampler_with_itself(self):
        with tempfile.TemporaryDirectory() as d:
            files=[]
            for step in (1,2):
                folder=Path(d)/f'step{step}'
                (folder/'sticky50').mkdir(parents=True)
                for rank in range(4):
                    for j,sub in enumerate((folder,folder/'sticky50')):
                        t=np.zeros((1,1,80,19))
                        t[...,12]=4
                        t[0,0,4,8]=(5 if j==0 else 8)*step
                        record_match(sub,'ffa',rank,rank,t,np.zeros((1,2)),{})
                a,b,_=paired_matches(folder,'ffa',4)
                path=folder/'summary.json'
                path.write_text(json.dumps(dict(step=step,seen=step*100,
                    matches={'ffa':dict(a,worlds=4)},sticky50_matches={'ffa':dict(b,worlds=4)})))
                files.append(path)
            text=progress_report(files[::-1])
            self.assertIn('Change from 100 to 200 decisions',text)
            self.assertIn('| Damage per exchange | +5.000 [+5.000, +5.000] | +8.000 [+8.000, +8.000]',text)

    def test_paired_contact_outcomes(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'step1'
            (path/'sticky50').mkdir(parents=True)
            for rank in [0,1]:
                for which,folder in enumerate((path,path/'sticky50')):
                    t=np.zeros((1,1,50+which*40,19))
                    t[...,12]=4
                    t[0,0,[0,16,33,34],9]=10
                    t[0,0,34,17]=1
                    if which:
                        t[0,0,[2,3,34],8]=20
                    record_match(folder,'full',rank,rank,t,np.zeros((1,3)),{})
            a,b,ci=paired_matches(path,'full',2)
            self.assertEqual(a['exchanges'],6)
            self.assertEqual(b['exchanges'],6)
            self.assertAlmostEqual(b['hit_exchange_pct'],200/3)
            self.assertEqual(b['damage_exchange'],20)
            self.assertEqual(ci['damage_exchange'],[20,20])
            record_match(path/'sticky50','full',0,123,t,np.zeros((1,3)),{})
            with self.assertRaises(AssertionError):
                paired_matches(path,'full',2)

    def test_temperature_moves_only(self):
        x=torch.randn(31,4,15)
        default=p.action_logits(x)
        self.assertTrue(torch.equal(default,p.action_logits(x,movement_temp=.35)))
        self.assertTrue(torch.equal(x,p.action_logits(x,movement_temp=.7)))
        def draw(temp):
            params=p.action_logits(x,movement_temp=temp).split(p.CHANNELS,-1)
            return p.EVAL.draw(params,torch.Generator().manual_seed(7))
        cold,hot=draw(.2),draw(1.)
        self.assertTrue(torch.equal(cold[...,:2],hot[...,:2]))
        self.assertTrue(torch.equal(cold[...,4:],hot[...,4:]))
        self.assertFalse(torch.equal(cold[...,2:4],hot[...,2:4]))
        with self.assertRaises(ValueError):
            p.collect(None,None,None,None,None,None,None,None,movement_temp=.5)

    def test_movement_windows(self):
        runs=np.zeros(160,dtype=bool)
        runs[:80]=runs[81:]=True
        np.testing.assert_array_equal(long_stops(runs),np.arange(160)<80)
        t=np.zeros((1,1,160,19))
        t[...,12]=4
        t[:,:,80:,0]=1000
        t[:,:,80:,5]=1
        t[:,:,80,17]=1
        r=metrics(per_world(t))
        self.assertEqual(r['stopped_pct'],100)
        self.assertEqual(r['stopped_5s_pct'],0)
        self.assertEqual(r['stopped_with_keys_pct'],50)
        self.assertEqual(r['displacement_4s'],0)
        self.assertEqual(r['under32_4s_pct'],100)
        self.assertEqual(r['at_least128_4s_pct'],0)
        t[0,0,:,0]+=np.arange(160)*3
        r=metrics(per_world(t))
        self.assertEqual(r['displacement_4s'],192)
        self.assertEqual(r['under32_4s_pct'],0)
        self.assertEqual(r['at_least128_4s_pct'],100)
        self.assertEqual(r['speed'],48)

    def test_return_and_life_boundary(self):
        trace=torch.zeros(1,1,161,19)
        trace[...,12]=4
        trace[0,0,-1,10]=1
        args=(torch.zeros(1,1,161,2),torch.zeros(1,1,161))
        a,b,_=p.returns(trace,*args,'ffa')
        self.assertAlmostEqual(a[0,0,0].item(),.995**160,places=5)
        self.assertEqual(b.abs().sum(),0)
        _,b,_=p.returns(trace,*args,'round')
        self.assertAlmostEqual(b[0,0].item(),.999**160,places=5)
        trace[0,0,40,11]=1
        a,_,_=p.returns(trace,*args,'ffa')
        self.assertAlmostEqual(a[0,0,40].item(),-.65,places=5)
        self.assertAlmostEqual(a[0,0,0].item(),-.65*.995**40,places=5)
        self.assertAlmostEqual(p.legacy_returns(trace,*args,'ffa')[0][0,0,0].item(),
                               -.65*.97**40,places=5)

    def test_group_displacements(self):
        net=nn.Module()
        net.planner=nn.Linear(2,2,bias=False)
        net.body=nn.Sequential(*[nn.Identity() for _ in range(4)],nn.Linear(2,1,bias=False))
        net.audio=nn.Linear(2,1,bias=False)
        net.extra=nn.Linear(4,4).requires_grad_(False)
        learner=p.Learner(net)
        opt=learner.optimizer()
        lookup={id(x):g['base'] for g in opt.param_groups for x in g['params']}
        self.assertEqual(lookup[id(net.planner.weight)],1e-5)
        self.assertEqual(lookup[id(net.body[4].weight)],5e-5)
        with torch.no_grad():
            for x in learner.parameters():
                x.fill_(1)
            ref=Displacement(learner)
            net.planner.weight.add_(.5)
            net.body[4].weight.add_(1)
            learner.critic[-1].weight.add_(10)
            net.extra.weight.add_(30)
        r=ref.measure(learner)
        self.assertEqual(r['policy']['parameters'],8)
        self.assertAlmostEqual(r['planner']['relative_pct'],50)
        self.assertAlmostEqual(r['action_output']['relative_pct'],100)
        self.assertEqual(r['audio']['relative_pct'],0)
        self.assertAlmostEqual(r['policy']['relative_pct'],100*(3/8)**.5)
        self.assertGreater(r['critic']['change_norm'],0)

    def test_games(self):
        t=torch.zeros(2,1,4,19)
        t[...,12]=4
        t[...,2:,0]=100.
        t[...,2,17]=1 # respawn teleport is not motion
        t[:,0,2,10]=1
        ids=torch.tensor([[0],[2]])
        scores=torch.tensor([[4,4,3],[1,1,3]])
        def result(mode):
            return summarize({k:x.item() for k,x in match_counts(t,mode,scores,ids).items()})
        ffa=result('ffa')
        self.assertEqual(ffa['mean_rank'],1.25)
        self.assertEqual(ffa['first'],1)
        self.assertEqual(ffa['kills'],2)
        self.assertEqual(ffa['speed'],0)
        self.assertEqual(ffa['stopped_pct'],100)
        self.assertEqual(result('tdm')['wins'],2)
        t[0,0,-1,14:16]=torch.tensor([1,4])
        self.assertEqual(result('late')['clock_wins'],1)

    def test_schedule_and_starts(self):
        self.assertEqual(len(modes(0,False,True)),4)
        self.assertEqual(modes(2*p.M,False,False),('ffa',))
        self.assertIn('full',modes(5*p.M+31,False,False))
        self.assertIn('tdm',modes(21*p.M,False,False))
        self.assertIn('late',modes(22*p.M,False,True))
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)/'step1'
            folder.mkdir()
            record_match(folder,'ffa',0,1,np.zeros(7),np.ones(2),{})
            with self.assertRaises(AssertionError):
                record_match(folder,'ffa',0,1,np.zeros(7),np.zeros(2),{})

    def test_host_gate(self):
        # Exercise the actual shell gate in an isolated tree with no Docker access.
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            script=root/'transformers/model6/pro_launch_rl.sh'
            script.parent.mkdir(parents=True)
            shutil.copyfile(Path(__file__).with_name(script.name),script)
            gate=root/'tmp_model6/rl/squad7/study19/protest/null_xy_deep'
            smoke=gate/'ppo_smoke_48937'
            smoke.mkdir(parents=True)
            fake=root/'tmux'
            fake.write_text('#!/bin/sh\nexit 1\n')
            fake.chmod(0o700)
            (gate/'train.log').write_text('Finished BC\n')
            (gate/'step48937.pt').write_bytes(b'fake')
            (gate/'events.jsonl').write_text(json.dumps(dict(event='full_stop',step=48937,
                                                           completed=True,seen=10)))
            launch=script.with_name('pro_ppo.sh')
            launch.write_text('set -e\n[[ $1 == protest && $2 == start ]]\necho launch >>started\n'
                              'mkdir -p tmp_model6/rl/squad7/study19/protest/null_xy_deep/ppo\n'
                              'echo \'{"event": "ppo_stop", "complete": true}\' > '
                              'tmp_model6/rl/squad7/study19/protest/null_xy_deep/ppo/events.jsonl\n')
            def run():
                return subprocess.run(['bash',script,'protest'],cwd=root,timeout=10,
                    env=dict(os.environ,PATH=str(root)+':'+os.environ['PATH'])).returncode
            self.assertNotEqual(run(),0)
            (gate/'ppo_preflight.log').write_text('PPO integration passed today\n')
            cfg=dict(step=48937,seen=10,smoke=True,world_size=4,version=2,
                     individual_gamma=.97,rates=p.RATES)
            records=[dict(event='ppo_start',identity=cfg),
                     dict(event='ppo_benchmark',step=5,matches=dict.fromkeys(modes(0,True,True))),
                     dict(event='ppo_stop',step=5,complete=True)]
            def write():
                (smoke/'events.jsonl').write_text('\n'.join(map(json.dumps,records)))
            write()
            self.assertNotEqual(run(),0)
            self.assertFalse((root/'started').exists())
            cfg['individual_gamma']=p.INDIVIDUAL_GAMMA
            write()
            self.assertEqual(run(),0)
            (gate/'ppo/latest.pt').touch()
            self.assertNotEqual(run(),0)
            self.assertEqual((root/'started').read_text(),'launch\n')
