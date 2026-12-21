"""Small inference-only live/replay comparison, separate from the training process."""
import gc
import torch

from . import pro_ppo as p


@torch.no_grad()
def monitor(args):
    """Check one of the two renderers in a disposable single-rank job."""
    import tempfile
    from pathlib import Path
    from torch import distributed as dist
    torch.cuda.set_per_process_memory_fraction(.10)
    with tempfile.TemporaryDirectory() as work:
        root=Path(work)
        dist.init_process_group('nccl',rank=0,world_size=1,init_method=(root/'rdzv').as_uri())
        try:
            rows,roads,index=p.feed.manifest()
            src=p.ROOT/args.name/p.ARM/f'step{args.step}.pt'
            learner,_=p.load_bc(src,index,test=True)
            drift=p.Displacement(learner)
            learner.cuda().eval()
            bank=p.feed.load_scenes()
            hud=p.feed.TeamHUD('cuda')
            front=p.feed.Frozen(batch=p.REHEARSAL_BATCH)
            counts=[{k:0 for k in g} for g in p.BUDGET]
            def report(kind,**data):
                assert data['weights']['policy']['change_norm']==0
                print(kind,data['step'],data['dev'],data['matches'],flush=True)
            if args.check_monitor:
                with p.feed.Renderer(p.feed.TEAM_BUILD/'libeval.so',p.feed.ASSET,'de_dust2',10,backend='optix') as r:
                    for step in (0,1,1):
                        p.benchmark(root,step,counts,True,True,learner,drift,r,bank,
                                    front.vision,hud,p.collect,report)
                return
            demo=p.demo_histograms(rows,0,True)
            assert demo[8].sum()>0
            replay=p.Rehearsal(front,rows,roads)
            try:
                data,valid,action,pose=replay.sample(7190000)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    a,z,_=p.sensory(learner.net,data,tile=16)
                loss=p.imitation(a,action,valid[...,None].expand_as(action[...,0]))[0]
                loss+=p.RECIPE['trajectory']*learner.net.losses(z.float(),None,pose[None])[0]
                print('rehearsal',int(valid.sum()),float(loss),flush=True)
                assert torch.isfinite(loss) and valid.any()
            finally:
                replay.online.close()
        finally:
            dist.destroy_process_group()


@torch.no_grad()
def check(args):
    torch.cuda.set_per_process_memory_fraction(.075)
    _,_,index=p.feed.manifest()
    root=p.ROOT/args.name/p.ARM
    learner,identity=p.load_bc(root/f'step{args.step}.pt',index,test=True)
    learner.cuda().eval()
    learner.sticky50=args.check_sticky50
    learner.tile=16
    vision=p.feed.encoder(p.feed.VISION)
    hud=p.feed.TeamHUD('cuda')
    bank=p.feed.load_scenes()
    print('checking',identity,flush=True)
    with p.feed.Renderer(p.feed.TEAM_BUILD/'libeval.so',p.feed.ASSET,'de_dust2',5,backend='optix') as r:
        for i,mode in enumerate(('ffa','tdm','round')):
            env=p.worlds(r,bank,mode,1)
            eye=p.Camera(env,learner.net,vision)
            try:
                trace,mem,(old,value,raw)=p.collect(env,eye,learner.net,learner.critic,hud,mode,
                                                   887110+i,True,sticky50=learner.sticky50)
                packed=mem.inputs(0,trace[0])
                del mem
                short,shared,adv=p.returns(trace,value,torch.zeros_like(trace[...,0]),mode)
                loss,stats=learner(packed,trace[0],old[0],raw[0],short[0],shared[0],adv[0],None)
                print(mode,'stats',stats.tolist(),'active',len(packed[0]),'stereo',eye.distinct,
                      'resets',int(trace[...,17].sum()),'gb',torch.cuda.max_memory_allocated()/1e9,flush=True)
                if not torch.isfinite(stats).all() or stats[0]>p.MAX_KL or (stats[1]-1).abs()>.05:
                    raise RuntimeError('live/replay PPO distribution mismatch')
                if mode=='tdm' and not learner.sticky50:
                    # Use this same rollout for an isolated CPU gradient test.
                    p.store(root/f'check{args.step}.pt',dict(packed=tuple(x.cpu() for x in packed),
                        batch=tuple(x.cpu() for x in (trace[0],old[0],raw[0],short[0],shared[0],adv[0]))))
                del packed,raw,value,old,trace
            finally:
                eye.close()
                del learner.net.current
                del eye,env
                gc.collect()
                torch.cuda.empty_cache()


def gradient(name,step):
    """CPU backward and optimizer test on a saved TDM rollout. No weight file is written."""
    assert name.isidentifier()
    root=p.ROOT/name/p.ARM
    src=root/f'step{step}.pt'
    cfg=torch.load(src,map_location='cpu',weights_only=True,mmap=True)['config']
    model,_=p.load_bc(src,cfg['index'],test=True)
    data=torch.load(root/f'check{step}.pt',map_location='cpu',weights_only=True,mmap=True)
    packed=tuple(x.float() if x.dtype==torch.bfloat16 else x for x in data['packed'])
    model.tile=32
    opt=model.optimizer()
    loss,stats=model(packed,*data['batch'],None)
    assert torch.isfinite(stats).all() and stats[0]<p.MAX_KL,stats
    loss.backward()
    print('loss',float(loss.detach()),'stats',stats.tolist())
    groups={g['name']:max((x for x in g['params'] if x.grad is not None),
                          key=lambda x:x.grad.abs().max().item()) for g in opt.param_groups}
    before={k:x.detach().clone() for k,x in groups.items()}
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),.8,error_if_nonfinite=True)
    opt.step()
    changes={k:(x.detach()-before[k]).abs().max().item() for k,x in groups.items()}
    print('gradient norm',float(norm),'max parameter updates',changes)
    assert min(changes.values())>0 and all(x.isfinite().all() for x in model.parameters())


def distributed(name,step):
    """Run the actual PPO update loop on four CPU ranks on a disposable rollout."""
    from torch import distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from .pro_ppo import update
    assert name.isidentifier()
    dist.init_process_group("gloo")
    try:
        assert dist.get_world_size()==4
        root=p.ROOT/name/p.ARM
        src=root/f'step{step}.pt'
        cfg=torch.load(src,map_location='cpu',weights_only=True,mmap=True)['config']
        model,_=p.load_bc(src,cfg['index'],test=True)
        model.tile=32
        data=torch.load(root/f'check{step}.pt',map_location='cpu',weights_only=True,mmap=True)
        packed=tuple(x.float() if x.dtype==torch.bfloat16 else x for x in data['packed'])
        trace,old,raw,*_=data['batch']
        class Recorded:
            def inputs(self,i,part):
                assert i==0 and torch.equal(part,trace)
                return packed
        opt=model.optimizer()
        ddp=DistributedDataParallel(model,gradient_as_bucket_view=True,find_unused_parameters=True)
        drift=p.Displacement(model) if not dist.get_rank() else None
        before=[x.detach().clone() for x in (model.net.query.weight,model.net.audio.out.weight,
                model.net.intent.weight,model.critic[-1].weight)]
        v=torch.zeros(1,*trace.shape[:2],2)
        style=torch.zeros_like(v[...,0])
        # Distinct advantage on each rank exercises gradient synchronization.
        style[...,4]=.01*dist.get_rank()
        rate,stats=update(ddp,opt,Recorded(),trace[None],(old[None],v,raw[None]),
                          style,None,'tdm',13,.025,smoke=True)
        updates=[]
        for x,start in zip((model.net.query.weight,model.net.audio.out.weight,
                             model.net.intent.weight,model.critic[-1].weight),before):
            updates.append(float((x.detach()-start).abs().max()))
            ref=x.detach().clone()
            dist.broadcast(ref,src=0)
            assert torch.equal(x,ref)
        assert min(updates)>0,updates
        if not dist.get_rank():
            changes=drift.measure(model)
            assert all(changes[k]['change_norm']>0 for k in
                       ('policy','planner','audio','action_output','critic'))
            assert stats['lrs']['planner']==.025*1e-5
            print('DDP parameters matched',updates,rate,stats,
                  {k:v['relative_pct'] for k,v in changes.items()})
    finally:
        dist.destroy_process_group()


def audit_combat():
    """Read-only check of the actual mixed branch and its optimizer on CPU."""
    from .pro_sft_fit import Combat,digest
    root=p.ROOT/'pro19'/p.ARM
    def read(path):
        return torch.load(path,weights_only=True,map_location='cpu',mmap=True)
    parent=read(root/'ppo/latest.pt')
    branch=root/'ppo_combat913'
    state=read(branch/'latest.pt')
    initial=read(branch/'step913.pt')
    identity=state['identity']
    p.validate_combat_resume(state,initial['config']['identity'])
    assert identity['version']==4
    assert initial['counts']==parent['counts'] and initial['step']==parent['step']==913
    for k,t in initial['net'].items():
        if not k.startswith('combat.'):
            assert torch.equal(t,parent['model']['net.'+k]),k
    head={k[7:]:t for k,t in initial['net'].items() if k.startswith('combat.')}
    assert digest(head)==identity['combat']['digest']
    model=p.Learner(p.build(p.ARM,identity['seed']))
    opt=model.optimizer()
    model.net.combat=Combat(model.net.body,True)
    p.add_combat_group(model,opt)
    model.load_state_dict(state['model'],strict=True)
    opt.load_state_dict(state['optimizer'])
    if 'detector_lock' in identity:
        p.lock_detector(model.net)
        assert not any(t.requires_grad for t in model.net.detect.parameters())
        assert all(t.requires_grad for t in model.net.score.parameters())
        lock=identity['detector_lock']['after_step']
        path=branch/f'prelock{lock}.pt'
        if path.is_file() and lock<state['step']:
            before=read(path)['model']
            frozen=0
            for name,t in model.net.named_parameters():
                if name.partition('.')[0] in p.DETECTOR_PATH:
                    assert not t.requires_grad and torch.equal(t,before['net.'+name]),name
                    frozen+=t.numel()
            print('Detector parameters unchanged',frozen)
            for group in ('combat','planner','body','audio','trunk','score'):
                change=sum((t.detach()-before['net.'+name]).square().sum() for name,t in
                           model.net.named_parameters() if name.startswith(group+'.')).sqrt()
                assert torch.isfinite(change) and change>0,group
                print(group,'change',float(change))
    params=set(model.net.combat.parameters())
    assert params==set(opt.param_groups[-1]['params'])
    assert all(t.requires_grad for t in params)
    if state['step']==913:
        assert state['optimizer']['param_groups'][:-1]==parent['optimizer']['param_groups']
        torch.testing.assert_close(state['optimizer']['state'],parent['optimizer']['state'],rtol=0,atol=0)
        for key in ('counts','rate','recent'):
            torch.testing.assert_close(state[key],parent[key],rtol=0,atol=0)
        for key,t in parent['model'].items():
            assert torch.equal(t,state['model'][key]),key
        assert all(t not in opt.state for t in params)
    else:
        assert all(opt.state[t]['step']>0 for t in params)
        assert digest(model.net.combat.state_dict())!=identity['combat']['digest']
    print('Verified combat PPO resume',state['step'],state['counts'],
          'optimizer states',len(opt.state),'combat parameters',sum(t.numel() for t in params))


if __name__=='__main__':
    import sys
    if sys.argv[1:]==['audit-combat']:
        audit_combat()
    else:
        fn=distributed if 'RANK' in p.os.environ else gradient
        fn(sys.argv[1],int(sys.argv[2]))
