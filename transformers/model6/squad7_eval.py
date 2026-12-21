"""Paired closed-loop TDM/rounds with logged, randomized plan assignments."""
import gc
import json

import numpy as np
import torch

from .squad65_play import play
from .executor import relative
from .squad69_eval import Camera
from .squad69_shuffle import donor_table
from .squad69_stream import (ASSET,TEAM_BUILD,Renderer,TeamWorlds,TeamHUD,
                             VISION,encoder,load_scenes)
from .squad7 import Model7,position_scale,SCALE,ARMS
from .rl_squad7 import CONTROLS,STATIC_SIM,build,load

RANDOM_MODES = ('random','random_goal','random_hidden')
GUIDED = ('B_goal_sim','B_limit_sim')


def jobs(args):
    # All policies share the original G200 starts. World blocks contain six games.
    models = list(args.arms)
    if args.suite=='static_check':
        if min(args.blocks)<40:
            raise ValueError('follow-up checks use confirmation worlds')
        controls = [('B_static','no_plan'),('B_static_sim','no_plan'),
                    ('B_limit_sim','no_plan'),('B_limit_sim','no_goal'),
                    ('B_static_sim','cool'),('B_limit_sim','cool')]
        return [(name,m,'dm',b) for b in args.blocks for name,m in controls]
    if args.suite in ('static','static_confirm'):
        models = ('B_static',*STATIC_SIM)
        if args.suite=='static_confirm':
            if min(args.blocks)<40:
                raise ValueError('reserve new worlds for confirmation')
            return [(name,m,'dm',b) for b in args.blocks for name in models
                    for m in ('normal',*RANDOM_MODES) if name in GUIDED or m in ('normal','random')]
        common = [('normal','dm'),('normal','full'),('normal','late'),
                  ('no_plan','dm'),('random','dm'),('reverse','dm'),('no_goal','dm')]
        return [(name,m,k,b) for b in args.blocks for m,k in common for name in models
                if (m!='reverse' or name[0]=='B') and (m!='no_goal' or name in GUIDED)]
    if args.suite=='initial':
        models += ['base',*CONTROLS]
        primary = [('normal','dm'),('normal','full')]
    elif args.suite=='main':
        models += ['base',*CONTROLS]
        primary = [('normal','dm'),('normal','full'),('normal','late')]
    elif args.suite=='causal':
        models += ['base','G']
        primary = [('random','dm'),('no_plan','dm'),('swap','dm')]
    elif args.suite=='simplify':
        models = ['B','D']
        primary = [(m,'dm') for m in ('hold','reverse','no_spatial','no_gru','no_prev',
                                      'reset','slow_refresh')]
    elif args.suite=='quick':
        primary = [('normal','dm')]
    elif args.suite=='lite':
        primary = [('normal','dm'),('normal','full'),('normal','late'),
                   ('no_plan','dm'),('random','dm'),('swap','dm')]
    elif args.suite in ('confirm','reassign'):
        # Lock this list before the extra training finishes. No reuse of selection worlds.
        if min(args.blocks)<20:
            raise ValueError('confirmation needs fresh worlds')
        if args.suite=='reassign':
            # Follow up the directional test separately on the held-out worlds.
            return [(name,'random','dm',b) for b in args.blocks for name in ('A_sim','B_sim')]
        return [(name,mode,'dm',b) for b in args.blocks for name,mode in
                [('B','no_gru'),('B','normal'),('G','normal'),('B_static','normal'),
                 ('A_lite','normal'),('B_lite','normal'),('A_sim','normal'),('B_sim','normal')]]
    else:
        raise ValueError(args.suite)
    return [(n,m,k,b) for b in args.blocks for m,k in primary for n in models]


def knots(net,states):
    if isinstance(net,Model7):
        pos,look,_ = net.forecast7(states)
        return torch.cat((pos*position_scale(pos),look),-1)[...,7::8,:]
    x = states[...,128:152].unflatten(-1,(4,6))
    return torch.cat((x[...,:3]*x.new_tensor(SCALE)[:,None]*x.new_tensor([1.,1.,.32]),x[...,3:]),-1)


class Assignment:
    """The coin is independent of every feature and simulator action RNG.

    Random treatment swaps the entire latent sequence of each live player with
    a teammate for one planning interval. A singleton keeps its own plan.
    """
    def __init__(self,net,worlds,seed):
        rng = np.random.default_rng(seed+81000)
        dev = net.planner.freq.device
        self.table = torch.tensor(np.stack([donor_table(rng.permutation(5)) for _ in range(worlds)]),
                                  device=dev)
        self.bits = 1 << torch.arange(5,device=dev)
        self.worlds = torch.arange(worlds,device=dev)
        self.coin = torch.tensor(rng.random((312,worlds))<.5,device=dev)
        self.net = net
        self.records = []

    def issue(self,z,states,alive,g):
        sender = self.table[self.worlds,(alive*self.bits).sum(-1)]
        mode = self.net.mode
        if mode in RANDOM_MODES:
            treated = self.coin[g]
        else:
            treated = torch.full_like(self.coin[g],self.net.mode=='swap')
        self.records.append((knots(self.net,states).squeeze(2),sender,treated))
        if mode not in ('swap',*RANDOM_MODES):
            return z
        index = torch.where(treated[:,None],sender,torch.arange(5,device=z.device))
        changed = z[self.worlds[:,None],index]
        if mode in ('random_goal','random_hidden'):
            if z.size(-1)!=131:
                raise ValueError('component swaps require explicit XY goals')
            latent,goal = (z,changed) if mode=='random_goal' else (changed,z)
            return torch.cat((latent[...,:128],goal[...,128:]),-1)
        return changed

    def save(self):
        forecast,peer,swap = zip(*self.records)
        return dict(forecast=torch.stack(forecast,2).cpu().numpy(),
                    peer=torch.stack(peer,2).cpu().numpy(),swap=torch.stack(swap,1).cpu().numpy())


def attach_reference(net):
    # The unmodified G200 action path receives the original 158 values.
    original = net.plan_group
    def issue(raw,alive,reset,comm,cache=None,offset=0):
        z = original(raw,alive,reset,comm,cache,offset)
        return net.experiment.issue(z,z,alive[:,:,0],offset)
    net.plan_group = issue


@torch.no_grad()
def heldout(net):
    """Fixed demo observations and shifted human commands. No target is an actor input."""
    from .rl_squad69 import rows,batches
    seq = rows('dev','human')
    totals = []
    errors = []
    original_mode = net.mode
    modes = ['normal','no_plan']
    if isinstance(net,Model7):
        modes += ['hold','reverse','no_spatial']
        if not (net.static or net.compact):
            modes += ['no_prev','no_gru']
        if net.guided:
            modes.append('no_goal')
    for data in batches(zip(seq[::2],seq[1::2])):
        live,reset,a,valid = (data[k] for k in ('live','fresh','action','ticks'))
        w,s,t = live.shape
        f = net.features(*(data[k].flatten(0,1) for k in ('rgb','patches','motion','fresh')))[0]
        f = f.view(w,s,t,-1)
        out = []
        for mode in modes:
            net.mode = original_mode if mode=='normal' else mode
            if isinstance(net,Model7):
                p,_,states,_ = net.sequence(f,live,reset,a,valid>0)
            else:
                from .squad66 import Joint
                p,_,states = Joint.forward(net,f,live,reset)
            ok = valid>0
            keys = a[...,0,2:4]
            use = ok & (keys<3).all(-1)
            pred = p[...,0,2:8].unflatten(-1,(2,3)).argmax(-1)
            mouse = ((p[...,:2]-a[...,:2])*(torch.arange(4,device=p.device)<valid[...,None])[...,None]).sum(-2)
            if mode=='normal':
                original = pred
                forecast = knots(net,states)
                start = torch.arange(0,t,8,device=f.device)
                end = start[:,None]+start.new_tensor([8,16,24,32])
                origin = data['pose'][:,:,start,None]
                later = data['pose'][:,:,end]
                target = relative(origin,later)
                alive = (origin[...,7]>0)&(later[...,7]>0)
                yaw,pitch = target[...,3].deg2rad(),-later[...,4].deg2rad()
                look = torch.stack((pitch.cos()*yaw.cos(),pitch.cos()*yaw.sin(),pitch.sin()),-1)
                angle = (forecast[...,3:]*look).sum(-1).clamp(-1,1).acos().rad2deg()
                dist = (forecast[...,:2]-target[...,:2]).norm(dim=-1)
                errors.append(torch.stack([alive,dist*alive,angle*alive],-1).sum((0,1,2)))
            out.append(torch.stack([use.sum(),((pred==keys).all(-1)&use).sum(),ok.sum(),
                                    (mouse.norm(dim=-1)*ok).sum(),((pred!=original).any(-1)&use).sum()]))
        net.mode = original_mode
        totals.append(torch.stack(out))
    result = {}
    for mode,(n,correct,t,err,changed) in zip(modes,torch.stack(totals).sum(0).tolist()):
        result[mode] = dict(keys=correct/n,mouse=err/t,flip=changed/n,n=int(n))
    result['forecast'] = {str((j+1)/2):dict(n=int(n),xy=xy/n,view=angle/n)
                          for j,(n,xy,angle) in enumerate(torch.stack(errors).sum(0).tolist())}
    return result


def filename(root,step,name,mode,kind,b):
    return root/'matches'/f'{step}_{name}_{mode}_{kind}_{b}.npz'


@torch.no_grad()
def evaluate(root,rank,args):
    folder = root/('confirm' if args.suite in ('confirm','reassign','static_confirm','static_check') else 'matches')
    folder.mkdir(exist_ok=True)
    def destination(job):
        return folder/filename(root,args.until,*job).name
    mine = [j for j in jobs(args)[rank::4] if not destination(j).exists()]
    if not mine:
        return
    n = 6
    vision = encoder(VISION)
    hud = TeamHUD('cuda')
    with Renderer(TEAM_BUILD/'libeval.so',ASSET,'de_dust2',n*5,backend='optix') as r:
        bank = load_scenes()
        dm = TeamWorlds(r,bank,n,dm=True,seats=5,spacing=800,reaction=12,inplace=True)
        rd = TeamWorlds(r,bank,n,dm=False,seats=5,inplace=True)
        for name in sorted(set(j[0] for j in mine)):
            saved = load(root/'resume.pt' if name=='base' else root/name/f'step{args.until}.pt')
            if name!='base' and (saved['config']['name']!=name or saved['step']!=args.until):
                raise ValueError('wrong evaluated checkpoint')
            if name in ('base','G'):
                net = build(name,saved['net'])
            else:
                base = load(root/'resume.pt')
                net = build(name,base['net'])
                if saved['config'].get('stereo',False):
                    if not args.stereo:
                        raise ValueError('load this checkpoint with --stereo')
                    from .sound_cues import profile
                    if {k:v for k,v in saved['config'].items() if k.startswith('sound_')} != profile():
                        raise ValueError('set M7_SOUND and acoustic weights to match training')
                    net.enable_stereo()
                net.load_state_dict(saved['net'],strict=True)
                del base
            del saved
            net.cuda().eval()
            if any(j[0]==name and j[1:] == ('normal','dm',0) for j in mine):
                label = folder/f'{args.until}_{name}_dev.json'
                label.write_text(json.dumps(heldout(net),allow_nan=False))
            if name in ('base','G'):
                attach_reference(net)
            if hasattr(net.trunk,'audio'):
                from .sound_live import ListeningCamera
                eye = ListeningCamera(dm,net,vision)
            else:
                eye = Camera(dm,net,vision)
            for job in mine:
                if job[0]!=name:
                    continue
                _,mode,kind,b = job
                net.mode = 'no_prev' if name=='B_noprev' else mode
                net.max_groups = 120 if kind=='dm' else 312
                seed = 696000 + 10*b + {'dm':0,'late':1,'full':2}[kind]
                net.experiment = Assignment(net,n,seed)
                branch = None
                if (args.suite,mode) in (('static_confirm','normal'),('static_check','cool')):
                    from .squad7_fork import Fork
                    branch = Fork()
                trace,start,_,stats = play(dm if kind=='dm' else rd,eye,hud,net,kind,seed,branch=branch)
                data = net.experiment.save()
                if branch is not None:
                    data.update(branch.save())
                del net.experiment
                dest = destination(job)
                stats.update(arm=name,mode=mode,step=args.until)
                with dest.with_suffix('.partial').open('wb') as fp:
                    np.savez_compressed(fp,trace=trace.cpu().numpy(),start=start.cpu().numpy(),
                                        info=json.dumps(stats),**data)
                dest.with_suffix('.partial').replace(dest)
                print('saved',dest,flush=True)
            if hasattr(eye,'close'):
                eye.close()
            del eye,net
            gc.collect()
            torch.cuda.empty_cache()
