"""Online Dust II episodes. One real camera per live controlled player."""
import torch
import torch.nn.functional as F

from .decoder import Decoder,execute
from .single import CHANNELS
from .single_live import TRAIN
from .squad65_play import setup
from .squad69_eval import Camera
from .team_env import activity


class RolloutCamera(Camera):
    def step(self):
        motion = self.motion.live(self.rgb,self.reset)
        patches = self.vision(self.rgb).bfloat16()
        x,_ = self.net.features(self.rgb[:,None],patches[:,None],motion,self.reset[:,None],self.cache)
        return x[:,0],patches,motion[:,0]


class Replay:
    """Hold only a single on-policy batch. The visual learner recomputes every trainable layer."""
    def __init__(self,n,t):
        self.rgb = torch.empty(n,t,240,320,3,dtype=torch.uint8,device='cuda')
        self.patches = torch.empty(n,t,300,384,dtype=torch.bfloat16,device='cuda')
        self.motion = torch.empty(n,t,440,device='cuda')

    def record(self,t,rgb,patches,motion):
        self.rgb[:,t].copy_(rgb)
        self.patches[:,t].copy_(patches)
        self.motion[:,t].copy_(motion)

    def inputs(self,ids,trace):
        b,s,t,_ = trace.shape
        mask = trace[...,12]>0
        fresh = trace[...,17].bool()
        if s==1:
            mask = F.pad(mask,(0,0,0,4))
            fresh = F.pad(fresh,(0,0,0,4),value=True)
        w,seat,time = torch.where(mask)
        flat = (w*5+seat)*t+time
        src = ids[w]*s+seat
        return (self.rgb[src,time],self.patches[src,time],self.motion[src,time],
                fresh[w,seat,time],flat,mask,fresh)


@torch.no_grad()
def rollout(env,eye,net,hud,mode,seed,smoke=False,evaluate=False):
    net.eval()
    w,n,s = env.count,env.n,env.seats
    kind = ('mixed' if mode=='round' else 'dm')
    if s==1:
        env.start(seed)
        initial = torch.cat((env.scan()[:,:env.participants,:12].flatten(1),env.ids()),1)
    else:
        initial = setup(env,seed,kind)
    eye.begin()
    ctl = net.stream(net,w)
    decoder = Decoder(sigma=0.,temp=.7,hold='move') if evaluate else TRAIN
    rng = torch.Generator(device='cuda').manual_seed(seed+50001)
    frames = 64 if smoke else 960 if env.dm else 2496
    memory = None if evaluate else Replay(n,frames)
    done = torch.zeros(w,device='cuda',dtype=torch.bool)
    trace,buf = [],[]
    for t in range(frames):
        env.project()
        rows = env.scan(contact=True)
        prior = env.select(rows)
        live = ((prior[...,7]>0)&~done[:,None]).flatten()
        fresh = eye.reset.clone()
        rgb = env.view()
        if s==5:
            hud(rgb,rows[:,:10].repeat_interleave(5,0),env.ids().flatten())
        eye.rgb.copy_(rgb)
        x,patches,motion = eye.controls()
        if not evaluate:
            memory.record(t,rgb,patches,motion)
        if s==1:
            # FFA has no teammates, fake images or cross-world communication.
            x = F.pad(x[:,None],(0,0,0,4)).flatten(0,1)
            mask = F.pad(live[:,None],(0,4)).flatten()
            reset = F.pad(fresh[:,None],(0,4),value=True).flatten()
            p,v = ctl(x,mask,reset)
            p,v = p[::5],v[::5]
        else:
            p,v = ctl(x,live,fresh)
        raw = decoder.draw(p.split(CHANNELS,-1),rng)
        u = execute(raw).masked_fill_(~live[:,None,None],0.)
        ev = env.play(u).view(w,s,8).clone()
        after = env.select(env.scan())
        record = activity(prior,after,ev)
        trace.append(torch.cat((prior[...,:5],u[:,0,2:4].view(w,s,2),record,ev[...,1:4],
                                ev[...,5:6],fresh.view(w,s,1),u[...,9].amax(-1).view(w,s,1)),-1))
        if not evaluate:
            buf.append((p,v,raw,live))
        done |= ev[:,0,1].bool()
        eye.reset.copy_((ev[...,7].flatten()==0)|done.repeat_interleave(s))
        if env.dm:
            if t+1<frames:
                env.reset_done()
        elif t%32==31 and done.all().item():
            break
    data = torch.stack(trace,2)
    if not smoke and not (data[...,13].sum(2)==1).all():
        raise RuntimeError('missing or duplicate terminal')
    if not torch.isfinite(data).all():
        raise RuntimeError('bad rollout')
    batch = tuple(torch.stack(c,1).unflatten(0,(w,s)) for c in zip(*buf))
    if batch and not torch.equal(batch[-1],data[...,12]>0):
        raise RuntimeError('mismatched active decisions')
    return data,memory,batch,initial
