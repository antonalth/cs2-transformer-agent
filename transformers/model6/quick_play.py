"""Causal replay and matched deathmatch evaluation for quick_team."""
import json

import numpy as np
import torch

from . import squad69_stream as feed
from .quick_sensory import ARMS, Sensory, build, predict
from .quick_team import OUT, DEV, T, local_flow, batch, evaluate, log
from .sound_live import ListeningCamera
from .squad65_play import play
from .squad69_eval import Camera


class SharedCamera(ListeningCamera):
    def __init__(self,env,net,vision):
        self.previous = torch.zeros_like(env.rgb)
        self.tail = torch.zeros(env.n,2,100,device='cuda')
        super().__init__(env,net,vision)

    def step(self):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            rgb = self.rgb
            p = self.vision(rgb).bfloat16()
            m = self.motion.live(rgb,self.reset)[:,0]
            pair = torch.stack([self.previous,rgb],1).flatten(0,1)
            cuts = self.reset.repeat_interleave(2)
            fields = torch.cat([local_flow(pair,cuts,*cfg)[1::2]
                                for cfg in ((32,16),(24,8))],-1).bfloat16()
            self.previous.copy_(rgb)
            pcm = torch.cat([self.tail.masked_fill(self.reset[:,None,None],0),self.pcm],-1)
            self.tail.copy_(self.pcm[:,:,-100:])
            x,v,d,aux = self.net.encode(rgb,p,m,fields,pcm)
            h = self.net.trunk.step(x,self.reset,self.cache)
            self.net.current = v,d,aux
            if getattr(self,"record",False):
                self.frozen_inputs = p,m
            return h,h[:,:0]


class Live:
    def __init__(self,net,worlds,comm=True,*,seats=5,critic=None):
        assert comm and seats in (1,5)
        self.seats,self.critic=seats,critic
        self.net,self.w,self.t = net,worlds,0
        # Avoid materializing the full 60-second cache twice at rollout startup.
        self.cache = net.planner.cache(worlds,groups=getattr(net,'max_groups',120),dtype=torch.bfloat16)
        self.z = torch.zeros(worlds*seats,8,128,device='cuda')
        self.last = torch.zeros(worlds*seats,device='cuda',dtype=torch.bool)
        self.reset = ~self.last

    def __call__(self,h,alive,fresh):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            n = len(h)
            cut = ~self.last | ~alive | fresh
            self.last = alive.clone()
            self.reset |= cut
            self.z.masked_fill_(cut[:,None,None],0.)
            i = (self.t-1)%8
            if self.net.mode=='reverse':
                i = 7-i
            if 'hold' in getattr(self.net,'opts',()) or self.net.mode=='hold':
                i = 0
            z = self.z[:,i]
            if self.net.mode=='no_plan':
                z = torch.zeros_like(z)
            out = self.net.act(h,z,*self.net.current,~fresh)
            value = None
            if self.critic is not None:
                value = self.critic(torch.cat((self.net.state(h),z),-1)).float()
            if self.t%8==0:
                def seats(x,pad_value=0):
                    x = x.view(self.w,self.seats,-1)
                    if self.seats==1:
                        x = torch.nn.functional.pad(x,(0,0,0,4),value=pad_value)
                    return x
                # A solo FFA world has four absent seats, never other worlds' players.
                plan = self.net.plans(seats(h)[:,:,None],seats(alive),seats(self.reset,True),
                                      cache=self.cache,offset=self.t//8)
                self.z = plan[:,:self.seats].reshape(n,32,128)[:,:8].masked_fill(~alive[:,None,None],0.)
                self.reset.zero_()
            self.t += 1
            return out,value


def replay(net,folder,args,*,inject=False):
    data = batch('dev',0)
    if inject:
        # Reset in the middle of a plan and again on a planner boundary.
        data['fresh'][1,0,19] = data['fresh'][1,1,32] = True
        mask = data['fresh'].flatten()
        for key in ('flow','motion','pcm'):
            data[key][mask] = 0
    with torch.autocast('cuda',dtype=torch.bfloat16):
        target = predict(net,data)[0][1]
    cache = net.trunk.new_cache(5,torch.bfloat16)
    stream = net.stream(net,1,True)
    outputs = []
    def at(key,i):
        return data[key][5*T:].unflatten(0,(5,T))[:,i]
    for i in range(T):
        cut = data['fresh'][1,:,i]
        rgb,p,m,pcm = [at(k,i) for k in ('rgb','patches','motion','pcm')]
        if isinstance(net,Sensory):
            prev = at('rgb',max(0,i-1))
            pairs = torch.stack([prev,rgb],1).flatten(0,1)
            local = torch.cat([local_flow(pairs,cut.repeat_interleave(2),*cfg)[1::2]
                               for cfg in ((32,16),(24,8))],-1).bfloat16()
            tail = at('pcm',max(0,i-1))[:,:,-100:].masked_fill(cut[:,None,None],0)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                x,*net.current = net.encode(rgb,p,m,local,torch.cat([tail,pcm],-1))
                h = net.trunk.step(x,cut,cache)
        else:
            sound = pcm[:,None] if hasattr(net.trunk,'audio') else None
            h,_ = net.features(rgb[:,None],p[:,None],m[:,None],cut[:,None],cache,sound=sound)
            h = h[:,0]
        outputs.append(stream(h,data['live'][1,:,i],cut)[0])
    outputs = torch.stack(outputs,1)
    diff = (outputs-target).abs()
    agree = sum((outputs[...,j:j+3].argmax(-1)==target[...,j:j+3].argmax(-1)).float().mean()
                for j in (2,5))*.5
    log(folder,'reset_check' if inject else 'stream',step=args.steps,mean=float(diff.mean()),maximum=float(diff.max()),
        mouse=float(diff[...,:2].mean()),agree=float(agree),resets=int(data['fresh'][1].sum()))
    if not torch.isfinite(diff).all() or agree<.90 or diff.mean()>.05:
        raise RuntimeError('batched and online predictions disagree')


@torch.no_grad()
def run(args,rank):
    assert args.name.isidentifier()
    ref = args.stage=='ref'
    arm = ARMS[rank] if not ref else 'legacy'
    folder = OUT/args.name/(arm if not ref else 'archive')
    folder.mkdir(exist_ok=True,parents=True)
    src = OUT/'static01/B_static_sim/step4096.pt' if ref else folder/f'step{args.steps}.pt'
    net = build(arm,args.seed)
    saved = torch.load(src,map_location='cpu',weights_only=True,mmap=True)
    if ref:
        del net.trunk.audio
    net.load_state_dict(saved['net'],strict=True)
    del saved
    net = net.eval().cuda()
    net.max_groups = 120
    if isinstance(net,Sensory):
        net.stream = Live
    if args.stage=='audit':
        replay(net,folder,args,inject=True)
        modes = ['normal','no_plan','reverse','silence','no_motion']
        if arm=='legacy':
            modes += ['no_read']
        else:
            modes += ['frame_only','personal']
            if arm!='pooled':
                modes += ['no_visual','no_sound']
        reference = []
        for mode in modes:
            evaluate(net,folder,args.steps,DEV,mode,reference)
        return
    if ref and rank==0:
        evaluate(net,folder,4096,DEV)
        net.eval()
    if not ref:
        replay(net,folder,args)
    if args.stage=='check':
        return
    n = 6
    vision = feed.encoder(feed.VISION)
    hud = feed.TeamHUD('cuda')
    with feed.Renderer(feed.TEAM_BUILD/'libeval.so',feed.ASSET,'de_dust2',n*5,backend='optix') as r:
        dm = feed.TeamWorlds(r,feed.load_scenes(),n,dm=True,seats=5,spacing=800,reaction=12,inplace=True)
        net.mode = args.mode
        camera = Camera if ref else SharedCamera if isinstance(net,Sensory) else ListeningCamera
        eye = camera(dm,net,vision)
        try:
            for block in (args.blocks[rank::4] if ref else args.blocks):
                step = 4096 if ref else args.steps
                dest = folder/f'dm-{step}-{args.mode}-{block}.npz'
                if dest.exists():
                    continue
                trace,initial,_,info = play(dm,eye,hud,net,'dm',696000+10*block)
                with dest.with_suffix('.partial').open('wb') as fp:
                    np.savez(fp,trace=trace.cpu().numpy(),initial=initial.cpu().numpy(),info=json.dumps(info))
                dest.with_suffix('.partial').replace(dest)
                log(folder,'match',step=step,block=block,mode=args.mode,**info)
        finally:
            if hasattr(eye,'close'):
                eye.close()
