"""Paired human handovers. Every model sees only the live view after takeover."""
import hashlib
import time

import torch

from .executor_data import ASSET, BUILD, WORK, CADENCE, STEPS, Display, Renderer, read, write
from .executor import plans
from .executor_eval import Live, compile_bridge, metrics, rollout, start
from .slow import SOURCE, Slow, tokens, stream_token
from .slow_live import Planner
from .slow_eval import load, head
from .routes import EPOCHS, Routes, choose, continuation, decode, select, overlap_cost
from .teacher_loop import StateArena


def restore(root,arm,epoch=None):
    f = arm if epoch is None else f'{arm}_{epoch}'
    saved = torch.load(root/f'{f}.pt',map_location='cpu',weights_only=True)
    if saved['arm']!=arm:
        raise ValueError('wrong route weights')
    net = Routes(arm).cuda().eval().requires_grad_(False)
    net.load_state_dict(saved['state'])
    return net


class Follow:
    def __init__(self,model,prefix,temperature,commit,seed,join=0.):
        self.model = model
        self.temperature = temperature
        self.commit = commit
        self.join = join
        self.plan = None
        self.rng = torch.Generator(device=prefix.device).manual_seed(seed)
        self.state = None
        self.history = []
        self.age = 0
        if prefix.size(1):
            self.state = model(tokens(prefix))[-1]
            self.history = list(prefix[:,-CADENCE:].float().unbind(1))

    def __call__(self,h):
        if len(self.history) in (0,CADENCE):
            feat = stream_token(h,self.history)
            logits,bank,_,self.state = self.model(feat[:,None],self.state)
            if self.age==0:
                score = logits[:,0]
                if self.join and self.plan is not None:
                    score = score-self.join*overlap_cost(self.plan,bank[:,0],self.commit)
                index = choose(score,self.temperature,self.rng)
                self.plan = decode(select(bank[:,0],index))
            self.current = continuation(self.plan,self.age)
            self.age = (self.age+1)%self.commit
            self.history.clear()
        self.history.append(h.clone())
        return self.current


def variants(arm,split):
    # history in seconds, sampling temperature, commitment in half-seconds, weights
    cases = {'mode':(60,0,1,None),'cold':(0,0,1,None),'four':(4,0,1,None),
             'thirty':(30,0,1,None),'fixed':(60,0,4,None)}
    if arm!='mean':
        cases.update(draw=(60,.85,1,None),second=(60,.85,2,None),two=(60,.85,4,None))
    if split=='dev':
        cases.update({f'epoch{e}':(60,0,1,e) for e in EPOCHS})
    if arm=='mean':
        cases.update(oracle=None,visual=None,previous=None,previous4=None)
    return cases


@torch.no_grad()
def evaluate(root,args):
    torch.manual_seed(6204)
    data = read(root,args.split)
    arm,split = args.arm,args.split
    variants_here = variants(arm,split)
    models = {e:restore(root,arm,e) for e in {v[-1] for v in variants_here.values() if v}}
    fast = head(root.parent/SOURCE,'hybridbias')
    vision = head(root.parent/SOURCE,'visual')
    old = Slow('memory').cuda().eval()
    old.load_state_dict(load(root.parent/'sp62_01','memory')['state'])
    n = len(data['names'])
    offset = 60*16
    if data['h'].size(1)!=offset+STEPS:
        raise ValueError('expected one minute of history')
    reference = data['pose'][:,offset:]
    torch.testing.assert_close(reference[:,0],data['init'][:,1,:5],atol=0,rtol=0)
    batch = 64
    bridge = compile_bridge()
    results = {m:[] for m in variants_here}
    digests = []
    begin = time.monotonic()
    with Renderer(BUILD/'libm6render.so',ASSET,'de_dust2',batch,backend='optix') as r:
        env = StateArena(r,BUILD/'libm6sim.so')
        env.display = Display(r,WORK,mesh=True)
        env.check_state(6205)
        env.verify(6205)
        actor = Live(env)
        for i in range(0,n,batch):
            size = min(n-i,batch)
            ids = torch.arange(i,i+batch,device='cuda').clamp_max(n-1)
            ref = reference[ids]
            saved = start(env,bridge,data['init'][ids],6830+i)
            digests.append(hashlib.sha256(saved[0][:size].cpu().numpy().tobytes()).hexdigest())
            prefix = data['h'][ids,:offset]
            for mode,spec in variants_here.items():
                policy = vision if mode=='visual' else fast
                path = planner = None
                if mode=='oracle':
                    path = plans(ref)
                elif mode=='visual':
                    path = ref.new_zeros(batch,8,8,5)
                elif mode.startswith('previous'):
                    planner = Planner(old,prefix if mode=='previous' else prefix[:,-64:])
                else:
                    history,temp,commit,epoch = spec
                    planner = Follow(models[epoch],prefix[:,offset-16*history:],temp,commit,95130+i)
                pos,act,ticks = rollout(env,actor,policy,saved,path,mode,None,planner=planner)
                if mode=='mode':
                    control = act
                row = metrics(pos,act,ref,ref,control)
                row['ticks'] = ticks
                if not torch.isfinite(pos).all() or not torch.isfinite(act).all():
                    raise ValueError('bad rollout')
                results[mode].append({k:v[:size] for k,v in row.items()})
            print('complete',i+size,'of',n,round(time.monotonic()-begin,2))
    records = {m:{k:torch.cat([row[k] for row in rows]).cpu() for k in rows[0]} for m,rows in results.items()}
    for mode,row in records.items():
        print(mode,'ADE yaw pass',*[round(float(x.float().mean()),3) for x in
              (row['dist'],row['yaw'],((row['dist']<=128)&(row['yaw']<=25)).all(1))])
    write(root/f'{split}_{arm}.pt',dict(arm=arm,results=records,digests=digests,
          series=[v[0] for v in data['names']],ref=reference.cpu()))
    print('saved',split,arm)
