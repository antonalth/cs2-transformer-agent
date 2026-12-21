"""Causality, feedback and streaming equivalence including death and delayed refresh."""
import unittest
import torch

from .squad66 import TeamMemory
from .squad69 import Model,LARGE
from .squad7 import Model7,ARMS,select_plan,position_scale,geometry


class Test7(unittest.TestCase):
    def test_mask_sharing_preserves_outputs_and_gradients(self):
        torch.manual_seed(533)
        net = TeamMemory(width=32,heads=4,layers=1)
        x = torch.randn(1,20,3,32,requires_grad=True)
        live = torch.ones(1,20,3,dtype=torch.bool)
        y = net(x,live,~live,True,slots=4)
        def expand(module,args):
            mask = args[3]
            return (*args[:3],torch.stack([mask[0]]*2+[mask[1]]*2)[None],*args[4:])
        hook = net.layers[0].register_forward_pre_hook(expand)
        z = net(x,live,~live,True,slots=4)
        hook.remove()
        torch.testing.assert_close(y,z)
        probe = torch.randn_like(y)
        torch.testing.assert_close(torch.autograd.grad(y,x,probe)[0],torch.autograd.grad(z,x,probe)[0])

    def test_clock(self):
        z = torch.arange(5*32).view(1,1,5,32,1).float()
        cut = torch.zeros(1,1,40,dtype=torch.bool)
        cut[:,:,0] = True
        cut[:,:,11] = True
        data,use = select_plan(z,cut,skip=torch.tensor([False,True,False,False,False]))
        self.assertEqual(data.flatten()[[1,8,9,10,11,16,17]].tolist(),[0,7,8,9,0,0,64])
        self.assertEqual(use.flatten()[[0,1,11,16,17]].tolist(),[False,True,False,False,True])
        self.assertEqual(select_plan(z,cut,mode='reverse')[0].flatten()[[1,8,9]].tolist(),[7,0,39])

    def test_targets(self):
        pose = torch.zeros(1,5,280,9)
        pose[...,7] = 1
        pose[...,0] = 2*torch.arange(280)
        pose[:,1,14:,7] = 0
        xyz,look,walk,valid,moving = geometry(pose,4)
        torch.testing.assert_close(xyz[0,0,0]*position_scale(pose),
                                   torch.arange(1,33)[:,None]*torch.tensor([2.,0,0]))
        self.assertTrue((look[...,0]==1).all())
        self.assertEqual(int(valid[0,1,0].sum()),13)
        self.assertEqual(int(moving[0,1,0].sum()),9)

    def test_native_respawn_never_labels_previous_life(self):
        pose = torch.zeros(1,5,100,14)
        pose[:,:,:64,7] = 100
        fresh = torch.zeros(1,5,64,dtype=torch.bool)
        fresh[:,:,0] = True
        fresh[:,1,12] = True
        _,_,_,ok,motion = geometry(pose,8,fresh)
        self.assertEqual(ok[0,1].sum(-1).tolist(),[11,3,32,32,31,23,15,7])
        self.assertEqual(motion[0,1].sum(-1).tolist(),[7,0,32,32,27,19,11,3])

    def test_one_seat_can_see_its_own_slots(self):
        net = TeamMemory(width=32,heads=4,layers=1)
        x = torch.randn(1,20,2,32)
        live = torch.ones(1,20,2,dtype=torch.bool)
        y = net(x,live,~live,False,slots=4)
        x[:,1,0,2] += 9
        z = net(x,live,~live,False,slots=4)
        self.assertGreater(float((y[:,0]-z[:,0]).detach().abs().max()),.0001)
        torch.testing.assert_close(y[:,4:],z[:,4:])

    def test_rollout(self):
        torch.manual_seed(7)
        with torch.device('meta'):
            template = Model(LARGE)
        # Test all new components against a small attention stack, plus a separate
        # integration check on the full real G200 weights in the launcher.
        cases = [(a,'regular') for a in ARMS]+[('A','compact'),('B','compact'),
                ('A','static'),('B','static'),('B','goal'),('B','limit')]
        for arm,kind in cases:
            compact = kind=='compact'
            with self.subTest(arm=arm,kind=kind):
                with torch.device('meta'):
                    net = Model7(arm,template.state_dict())
                    if compact:
                        net.simplify()
                    elif kind!='regular':
                        net.static_executor(guided=kind in ('goal','limit'),limited=kind=='limit')
                net.planner = TeamMemory(width=1024,heads=16,layers=1)
                for k in ('v7','slow','detail','body','action','value','visual'):
                    module = getattr(net,k)
                    module.to_empty(device='cpu')
                    for p in module.parameters():
                        torch.nn.init.normal_(p,std=.03)
                net.eval()
                net.max_groups = 4
                live = torch.ones(1,5,32,dtype=torch.bool)
                live[:,1,5:14] = False
                fresh = torch.zeros_like(live)
                fresh[:,:,0] = fresh[:,2,11] = True
                f = torch.randn(1,5,32,608 if compact else 2144)
                a = torch.randn(1,5,32,4,11)
                with torch.no_grad():
                    p,v,states,ctx = net.sequence(f,live,fresh,a,live)
                    ctl = net.stream(net,1)
                    result = []
                    for t in range(32):
                        u,_ = ctl(f[0,:,t],live[0,:,t],fresh[0,:,t])
                        ctl.observe_action(a[0,:,t])
                        result.append(u)
                    online = torch.stack(result,1)[None]
                    torch.testing.assert_close(p[live],online[live],atol=2e-5,rtol=2e-4)
                    if compact or net.static:
                        invalid = torch.full_like(a,float('nan'))
                        torch.testing.assert_close(p,net.sequence(f,live,fresh,invalid,live)[0])
                    if net.static:
                        net.mode = 'no_plan'
                        off = net.sequence(f,live,fresh,a,live)[0]
                        self.assertGreater(float((p-off).abs().max()),1.e-6)
                        net.mode = 'cool'
                        cold = net.sequence(f,live,fresh,a,live)[0]
                        torch.testing.assert_close(cold[...,2:8],2*p[...,2:8])
                        torch.testing.assert_close(cold[...,:2],p[...,:2])
                        torch.testing.assert_close(cold[...,8:],p[...,8:])
                        net.mode = 'normal'
                    if net.guided:
                        net.mode = 'no_goal'
                        off = net.sequence(f,live,fresh,a,live)[0]
                        torch.testing.assert_close(p[...,:2],off[...,:2])
                        torch.testing.assert_close(p[...,8:],off[...,8:])
                        self.assertGreater(float((p[...,2:8]-off[...,2:8]).abs().max()),1.e-6)
                        torch.testing.assert_close(p[:,:,0],off[:,:,0])
                        net.mode = 'normal'
                    # Current labels and future observations must be invisible.
                    a[:,:,8:] += 10
                    f[:,:,9:] += 10
                    p2,_,s2,_ = net.sequence(f,live,fresh,a,live)
                    torch.testing.assert_close(p[:,:,:9],p2[:,:,:9])
                    torch.testing.assert_close(states[:,:,:2],s2[:,:,:2])
                net.train()
                p,_,states,ctx = net.sequence(f,live,fresh,a,live)
                pose = torch.randn(1,5,272,9)
                pose[...,7] = 1
                short,region = net.losses(states,ctx,pose)
                (p.square().mean()+short+region).backward()
                modules = [net.v7.delta,net.planner.layers[0]]
                if not compact:
                    self.assertEqual(net.v7.region.weight.grad is not None,arm in 'CD')
                    modules.append(net.v7.spatial)
                    if net.static:
                        self.assertTrue(all(x.grad is None for x in net.v7.memory.parameters()))
                    else:
                        modules.append(net.v7.memory)
                    if net.guided:
                        modules.append(net.v7.walk)
                for m in modules:
                    self.assertTrue(any(x.grad is not None and x.grad.abs().max()>0 for x in m.parameters()))

@torch.no_grad()
def integration():
    from pathlib import Path
    from .slow_report import load
    ck = load(Path('/out/squad69/g200_main01/bc_latest.pt'))
    batch = load(Path('/out/squad69/data/dev_human_0.pt'))
    d = {k:v[:1] for k,v in batch.items() if isinstance(v,torch.Tensor)}
    for arm in ARMS:
        torch.manual_seed(7)
        net = Model7(arm,ck['net']).eval()
        p,v,z,ctx,_ = net(d)
        assert torch.isfinite(p).all()
        f = net.features(*(d[k].flatten(0,1) for k in ('rgb','patches','motion','fresh')))[0]
        ctl = net.stream(net,1)
        result = []
        for t in range(32):
            result.append(ctl(f[:,t],d['live'][0,:,t],d['fresh'][0,:,t])[0])
            ctl.observe_action(d['action'][0,:,t])
        diff = (torch.stack(result,1)[None]-p)[d['live']].abs()
        print(arm,ck['step'],p.shape,z.shape,'max difference',diff.max().item(),flush=True)
        assert diff.max()<.002
        del net,ctl


if __name__=='__main__':
    integration()


class TestFollow(unittest.TestCase):
    def test_interventions_change_only_assigned_components(self):
        from types import SimpleNamespace
        from .squad7_eval import Assignment
        net = SimpleNamespace(planner=SimpleNamespace(freq=torch.zeros(1)))
        assignment = Assignment(net,2,7)
        assignment.coin[0] = torch.tensor([True,False])
        a = torch.arange(5).view(1,5,1,1,1).expand(2,5,1,32,131).float()
        f = torch.zeros(2,5,1,152)
        live = torch.ones(2,5,dtype=torch.bool)
        live[0,2] = False
        for mode in ('normal','random','random_hidden','random_goal'):
            net.mode = mode
            z = assignment.issue(a,f,live,0)
            torch.testing.assert_close(a[1],z[1])
            torch.testing.assert_close(a[0,2],z[0,2])
            donor = assignment.records[-1][1][0]
            self.assertTrue((donor[live[0]]!=torch.arange(5)[live[0]]).all())
            expected = a[0,donor] if mode in ('random','random_hidden') else a[0]
            torch.testing.assert_close(z[0,...,:128],expected[...,:128])
            expected = a[0,donor] if mode in ('random','random_goal') else a[0]
            torch.testing.assert_close(z[0,...,128:],expected[...,128:])

    def test_single_player_fork(self):
        from .squad7_report import interval
        from .squad7_fork import measures
        tr = torch.zeros(2,5,32,18)
        forecast = torch.zeros(2,5,4,4,6)
        forecast[:,1,:,:,1] = 60
        swap = torch.zeros(2,2,9,8)
        swap[:,1,1:,1] = -12
        swap[:,1,5,7] = 1
        swap[:,1,5:,1] = 5000  # respawn must not affect the result
        seat = torch.zeros(2,2,dtype=torch.long)
        t = torch.tensor([[0,16],[0,16]])
        parts = dict(t=t,seat=seat,donor=seat+1,valid=t>=0,sham=t==0,swap=swap,
                     left=torch.zeros_like(swap),right=swap)
        x = measures(tr,forecast,parts,interval)
        self.assertEqual(x['sham_fail'],0)
        self.assertEqual(x['divergent']['toward']['mean'],12.)
        self.assertEqual(x['lateral']['right_minus_left']['mean'],12.)
        self.assertEqual(x['all']['closer']['mean'],12.)

    def test_reassignment_and_last_incomplete_window(self):
        from .squad7_report import follow
        tr = torch.zeros(2,5,96,18)
        tr[...,12] = 4
        tr[:,:,0,17] = 1
        tr[:,0,51,17] = 1
        tr[:,0,51:,0] = 10000.
        forecast = torch.zeros(2,5,12,4,6)
        forecast[...,0] = torch.arange(5)[None,:,None,None]*60
        peer = torch.tensor([1,2,3,4,0])[None,:,None].expand(2,5,12)
        coin = torch.arange(12)[None].expand(2,12)%2==1
        y = follow(tr,forecast,peer,coin)
        self.assertEqual(y['assignment']['divergent']['n'],110)
        self.assertEqual(y['assignment']['all']['mean'],0.)
        self.assertEqual(y['0.5']['n'],108)
