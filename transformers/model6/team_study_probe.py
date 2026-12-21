"""What spatial cues survive the trained audio encoder? Probes fit on synthetic audio only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np


ROOT = Path('/out/squad7/study19')
EVENTS = ROOT/'ears'


def extract(records):
    from .sound_compare import compare
    info = records[0]
    target = EVENTS/f"{info['split']}-{info['demo']}.npz"
    if target.exists():
        return
    events,labels = [],[]
    def collect(sim,real,metrics,front):
        events.append(np.stack([sim,real]))
        # shot, right, forward, reference energy rise, synthetic level.
        labels.append([metrics[0],metrics[2],front,metrics[4],metrics[16]])
    compare(records,6,True,None,2,True,capture=collect)
    with target.with_suffix('.partial').open('wb') as f:
        np.savez(f,wave=np.asarray(events,dtype=np.float32),labels=np.asarray(labels))
    target.with_suffix('.partial').replace(target)


def collect():
    from .sound_events import inventory
    EVENTS.mkdir(exist_ok=True)
    records = {split:inventory(split,4) for split in ('dev','test')}
    keys = [{g[0]['demo'] for g in group} for group in records.values()]
    assert keys[0] and keys[1] and not keys[0]&keys[1]
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(extract,records['dev']+records['test']))


def inputs(split):
    waves,labels,ids = [],[],[]
    for i,path in enumerate(sorted(EVENTS.glob(split+'-*.npz'))):
        with np.load(path,allow_pickle=False) as pack:
            if len(pack['wave']):
                waves.append(pack['wave'])
                labels.append(pack['labels'])
                ids.extend([i]*len(pack['wave']))
    return np.concatenate(waves),np.concatenate(labels),np.asarray(ids)


def features(wave,encoder,gain):
    import torch
    with torch.no_grad():
        pieces = []
        for x in torch.from_numpy(wave).split(256):
            z = encoder(x*gain)
            # Same four-way temporal pooling used by the policy.
            pieces.append(z.reshape(-1,96,4,6).mean(3).flatten(1))
        return torch.cat(pieces).numpy()


def solve(x,y):
    # Standardized ridge regression with equal class weights and a fixed penalty.
    s = np.where(y,1.,-1.)
    w = 1./np.where(y,y.mean(),1-y.mean())*.5
    mean = np.average(x,axis=0,weights=w)
    sd = np.sqrt(np.average((x-mean)**2,axis=0,weights=w)).clip(1e-6)
    u = (x-mean)/sd
    beta = np.linalg.solve(u.T@(w[:,None]*u)+len(x)*.1*np.eye(u.shape[1]),u.T@(s*w))
    return lambda v: ((v-mean)/sd)@beta


def accuracy(score,label,groups):
    pos = score>0
    return dict(n=len(label),games=len(np.unique(groups)),
                balanced=float(.5*(pos[label].mean()+(~pos[~label]).mean())))


def evaluate(x,y,test,meta,groups):
    def cases(labels,real):
        shot,right,front,rise,db = labels.T
        ok = rise>=6 if real else db>-55
        return dict(shot_side=(ok&(shot==1)&(abs(right)>.5),right>0),
                    step_side=(ok&(shot==0)&(abs(right)>.5),right>0),
                    front=(ok&(abs(front)>.7),front>0),
                    shot_step=(ok,shot==1))
    out = {}
    for key,(mask,target) in cases(y,False).items():
        ok,ref = cases(meta,True)[key]
        predict = solve(x[mask],target[mask])
        out[key] = {k:accuracy(predict(z[ok]),ref[ok],groups[ok]) for k,z in test.items()}
    return out


def score(args):
    import torch
    from .policy import stereo_encoder
    from .team_study_net import DeepWave,Spectral,StereoLevel
    train,truth,_ = inputs('dev')
    test,labels,ids = inputs('test')
    key = args.name
    values = {}
    # Simple physical baseline. Channels are left, right.
    for k,data in [('synthetic',test[:,0]),('recorded',test[:,1])]:
        right = (data[:,1]**2).sum(1)-(data[:,0]**2).sum(1)
        for event,shot in [('shot_side',1),('step_side',0)]:
            ok = (labels[:,0]==shot)&(labels[:,3]>=6)&(abs(labels[:,1])>.5)
            values.setdefault('louder_ear',{}).setdefault(event,{})[k] = accuracy(
                right[ok],labels[ok,1]>0,ids[ok])
    for arm in args.arms:
        torch.manual_seed(args.seed)
        opts = arm.split('_')
        encoder = (DeepWave() if 'deep' in opts else Spectral() if 'spec' in opts
                   else stereo_encoder(192)[:4]).eval()
        if 'level' in opts:
            encoder = StereoLevel(encoder)
        gain = 32 if 'audiogain' in opts else 1
        path = ROOT/key/arm/f'step{args.steps}.pt'
        ck = torch.load(path,weights_only=True,map_location='cpu',mmap=True)
        for version in ('initial','trained'):
            if version=='trained':
                encoder.load_state_dict({k[6:]:v for k,v in ck['net'].items() if k.startswith('audio.')})
            else:
                # Match exactly the random encoder before optimization.
                from .team_study_net import build
                net = build(arm,ck['config']['seed'])
                encoder.load_state_dict(net.audio.state_dict())
                del net
            x = features(train[:,0],encoder,gain)
            z = {k:features(w,encoder,gain) for k,w in
                 [('synthetic',test[:,0]),('recorded',test[:,1]),('swap',test[:,1,::-1].copy())]}
            report = evaluate(x,truth,z,labels,ids)
            values[arm+'_'+version] = report
            print(arm,version,[(k,round(v['recorded']['balanced'],3)) for k,v in report.items()],flush=True)
        del ck
    result = dict(settings=vars(args),train=len(train),test=len(test),metrics=values)
    (ROOT/key/f'{args.report}{args.steps}.json').write_text(json.dumps(result,allow_nan=False,indent=2))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--seed',type=int,default=1919)
    p.add_argument('--steps',type=int,default=3072)
    p.add_argument('--report',default='probes')
    p.add_argument('--arms',nargs='+',default=['null_xy','null_xy_audiogain','null_xy_deep','null_xy_spec'])
    args = p.parse_args()
    assert args.name.isidentifier() and args.report.isidentifier() and all(k.isidentifier() for k in args.arms)
    if args.name=='collect':
        collect()
    else:
        score(args)
