"""Evaluate the 2 Hz message under live, paired cs2.c feedback."""
import hashlib
import time
import torch

from .executor import Executor, plans
from .executor_data import ASSET, BUILD, WORK, CADENCE, STEPS, FUTURE, Display, Renderer, read, write
from .executor_eval import Live, compile_bridge, metrics, rollout, start
from .teacher_loop import StateArena
from .slow import SOURCE, Slow
from .slow_joint import JOINT, Joint
from .slow_live import Planner


def load(root,arm):
    state = torch.load(root/f'{arm}.pt',map_location='cpu',weights_only=True)
    if state['arm']!=arm:
        raise ValueError('wrong weights')
    return state


def head(source,arm):
    net = Executor(arm).cuda().eval()
    net.load_state_dict(load(source,arm)['state'])
    return net


def recipe(arm,warm):
    if arm=='plain':
        return ['live']
    runs = ['live','prefill'] if warm else ['live','swap']
    if warm and arm in ('memory','aux','latent','strong','turn'):
        runs.append('short')
    if not warm and arm not in ('frame','recent','local'):
        runs.append('forget')
    if not warm and arm=='both':
        runs.extend(('latent_only','route_only'))
    if arm=='frame':
        runs.extend(('oracle','visual'))
    return runs


@torch.no_grad()
def evaluate(root,args):
    torch.manual_seed(6204)
    source = root.parent/SOURCE
    arm,split = args.arm,args.split
    checkpoint = load(root,arm)
    model = (Joint(arm) if arm in JOINT else Slow(arm)).cuda().eval()
    model.load_state_dict(checkpoint['state'])
    oracle = head(source,'hybridbias')
    visual = head(source,'visual')
    executor = model.execute if arm in JOINT else oracle
    bridge = compile_bridge()
    data_sets = {}
    begin = time.monotonic()
    for warm in (False,True):
        data = read(root if warm else source,split)
        n = len(data['names'])
        batch = 32 if warm else 64
        offset = STEPS if warm else 0
        order = torch.randperm(n,generator=torch.Generator().manual_seed(6204))
        ref = data['pose'][order,offset:]
        init = data['init'][order]
        torch.testing.assert_close(init[:,1,:5],ref[:,0],rtol=0,atol=0)
        if n%batch or len(ref[0])!=STEPS-CADENCE+FUTURE+1:
            raise RuntimeError('invalid evaluation cohort')
        h = data['h'][order,:offset]
        groups = [data['names'][i][0] for i in order]
        conditions = recipe(arm,warm)
        results = {m:[] for m in conditions}
        digests = []
        with Renderer(BUILD/'libm6render.so',ASSET,'de_dust2',batch,backend='optix') as r:
            env = StateArena(r,BUILD/'libm6sim.so')
            env.display = Display(r,WORK,mesh=True)
            env.check_state(6205)
            env.verify(6205)
            actor = Live(env)
            for b in range(n//batch):
                sl = slice(batch*b,batch*(b+1))
                saved = start(env,bridge,init[sl],6206+b)
                digests.append(hashlib.sha256(saved[0].cpu().numpy().tobytes()).hexdigest())
                truth = plans(ref[sl])
                for mode in conditions:
                    if mode in ('oracle','visual'):
                        net = oracle if mode=='oracle' else visual
                        # The visual control is also given no future tensor values.
                        path = truth if mode=='oracle' else torch.zeros_like(truth)
                        planner = None
                    else:
                        net,path = executor,None
                        pre = h[sl] if mode=='prefill' else (h[sl,-CADENCE:] if mode=='short' else None)
                        planner = Planner(model,prefix=pre,
                            reset=mode=='forget',swap=mode if mode in ('swap','latent_only','route_only') else False)
                    pos,act,ticks = rollout(env,actor,net,saved,path,mode,None,planner=planner)
                    if mode=='live':
                        base = act
                    row = metrics(pos,act,ref[sl],ref[sl],base)
                    row['ticks'] = ticks
                    if planner is not None:
                        row['messages'] = torch.stack(planner.generated,1)
                    if not torch.isfinite(pos).all() or not torch.isfinite(act).all():
                        raise RuntimeError('nonfinite rollout')
                    results[mode].append(row)
                print('prefix' if warm else 'original',b+1,'of',n//batch,round(time.monotonic()-begin,2))
            del actor,env
        result = {k:{name:torch.cat([row[name] for row in rows]).cpu() for name in rows[0]}
                  for k,rows in results.items()}
        for name,row in result.items():
            success = ((row['dist']<=128)&(row['yaw']<=25)).all(1)
            print(name,'ADE FDE yaw pass distance keys',*[round(float(x.float().mean()),3) for x in
                  (row['dist'],row['dist'][:,-1],row['yaw'],success,row['distance'],row['keys'])])
        if not warm:
            control = torch.load(
                    source/f'{split}_visual.pt',map_location='cpu',weights_only=True,mmap=True)
            if digests!=control['digests'] or not torch.equal(order,control['index']):
                raise ValueError('different starts from original executor comparison')
        data_sets['extra' if warm else 'original'] = dict(index=order,series=groups,
                digests=digests,results=result,ref=ref.cpu())
    write(root/f'{split}_{arm}.pt',dict(arm=arm,data=data_sets,elapsed=time.monotonic()-begin))
    print('saved',split,arm)
