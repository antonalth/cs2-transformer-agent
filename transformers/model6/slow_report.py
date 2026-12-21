"""Report uncertainty over whole demo series and verify matched simulator feedback."""
import json
import torch

from .executor_report import bootstrap, summary
from .executor import wrap
from .slow import ARMS, SOURCE, tokens, targets, encode, decode, diagnostics
from .slow_joint import JOINT, Joint

MODELS = ARMS+JOINT


def load(path):
    return torch.load(path,weights_only=True,map_location='cpu',mmap=True)


def audit(root,source):
    seen = set()
    sizes = {}
    for folder,split in [(root,'train'),(source,'dev'),(source,'test'),(root,'dev'),(root,'test')]:
        names = sum([load(folder/f'{split}{g}.pt')['names'] for g in range(4)],[])
        groups = set(n[0] for n in names)
        if seen & groups:
            raise RuntimeError('shared training or evaluation series')
        seen |= groups
        next_tick = {}
        for series,sha,tick,rnd,slot in sorted(names):
            key = sha,rnd,slot
            if tick < next_tick.get(key,tick):
                raise RuntimeError('overlapping POV windows')
            next_tick[key] = tick+(512 if folder==root else 256)
        sizes[f'{folder.name}/{split}'] = dict(series=len(groups),clips=len(names))
    return sizes


def describe(row,ref):
    stats = summary(row,ref)
    stats['xy_at_half_seconds'] = [round(float(x),3) for x in row['dist'].mean(0)]
    stats['yaw_at_half_seconds'] = [round(float(x),3) for x in row['yaw'].mean(0)]
    return {k:v for k,v in stats.items() if k!='donor'}


@torch.no_grad()
def probe(root,split):
    """Same linear readout for each frozen code, irrespective of the training loss."""
    def samples(name):
        batches,labels = [],[]
        for g in range(4):
            part = load(root/f'{name}{g}.pt')
            ids = slice(None,None,12 if name=='train' else 1)
            batches.append(tokens(part['h'][ids]))
            labels.append(targets(part['pose'][ids],part['h'].size(1)))
        return torch.cat(batches),torch.cat(labels)
    train,y = samples('train')
    held,target = samples(split)
    result = {}
    for arm in ('latent','aux','strong','both','local'):
        net = Joint(arm).eval()
        net.load_state_dict(load(root/f'{arm}.pt')['state'])
        def features(x):
            z = net.slow(x)[0].flatten(0,1).double()
            return torch.cat((z,torch.ones_like(z[:,:1])),1)
        design = features(train)
        gram = design.T@design + torch.eye(design.size(1),dtype=design.dtype)*10
        w = torch.linalg.solve(gram,design.T@encode(y).flatten(0,1).double())
        pred = decode((features(held)@w).float().view_as(target))
        result[arm] = diagnostics(pred,target)
    return dict(train_clips=len(train),eval_clips=len(held),readout=result)


def scores(row):
    return dict(ade=row['dist'].mean(1),whole=((row['dist']<=128)&(row['yaw']<=25)).all(1).float())


def cohort(root,split,key,models):
    ref = models['frame']['data'][key]
    ci = bootstrap(ref['series'])
    wanted = ref['ref']
    distance = wanted[:,:65,:2].diff(dim=1).norm(dim=-1).sum(1)
    result = dict(starts=len(wanted),series=len(set(ref['series'])),travelling=int((distance>=128).sum()),
                  human_distance=float(distance.mean()),models={},comparisons={})
    turns = wrap(wanted[:,:65,3:5].diff(dim=1))
    result['human_angle_rate'] = float(turns.norm(dim=-1).sum(1).mean()/4)
    result['trials'] = sum(len(model['data'][key]['results'])*len(wanted) for model in models.values())
    baselines = ref['results']
    for name in ('oracle','visual'):
        if key=='original':
            arm = 'hybridbias' if name=='oracle' else 'visual'
            orig = load(root.parent/SOURCE/f'{split}_{arm}.pt')
            if ref['digests']!=orig['digests']:
                raise ValueError('baseline worlds changed')
            for item in ('pose','issued'):
                torch.testing.assert_close(baselines[name][item],orig['results']['correct'][item],atol=0,rtol=0)
        result[name] = describe(baselines[name],wanted)
        # Interventions are defined relative to a model's own live run.
        for metric in ('changed_keys','first_keys','first_mouse'):
            result[name].pop(metric)
    paths = {m:scores(baselines[m]) for m in ('visual','oracle')}
    for name,model in models.items():
        p = model['data'][key]
        if (p['digests']!=ref['digests'] or p['series']!=ref['series'] or
                not torch.equal(ref['index'],p['index']) or not torch.equal(wanted,p['ref'])):
            raise ValueError('unpaired evaluation')
        rows = p['results']
        if key=='extra' and name=='frame':
            torch.testing.assert_close(rows['live']['issued'],rows['prefill']['issued'],atol=0,rtol=0)
        if name=='plain' and rows['live']['messages'].any():
            raise ValueError('matched control saw a message')
        stats = {}
        for mode,row in rows.items():
            if mode in ('visual','oracle'):
                continue
            if not torch.isfinite(row['messages']).all():
                raise RuntimeError('invalid slow output')
            if (mode=='swap' and name!='plain') or mode in ('forget','latent_only','route_only'):
                # Up to the first decision every paired actor has the same visual input.
                original = rows['live']['messages'][:,0]
                actual = row['messages'][:,0]
                if mode=='forget':
                    torch.testing.assert_close(original,actual,atol=0,rtol=0)
                else:
                    other = original.view(-1,64,original.size(-1)).roll(32,1).flatten(0,1)
                    if mode=='latent_only':
                        other[:,64:] = original[:,64:]
                    if mode=='route_only':
                        other[:,:64] = original[:,:64]
                    torch.testing.assert_close(actual,other,atol=0,rtol=0)
            stats[mode] = describe(row,wanted)
            paths[name+'/'+mode] = scores(row)
        result['models'][name] = stats

    def compare(a,b):
        if a==b:
            return
        result['comparisons'][a+' - '+b] = {m:ci(paths[a][m],paths[b][m]) for m in ('ade','whole')}

    for name,stats in result['models'].items():
        live = name+'/live'
        main = name+'/prefill' if 'prefill' in stats else live
        for baseline in ('visual','oracle','plain/live'):
            compare(main,baseline)
            compare(live,baseline)
        for mode in stats:
            compare(name+'/'+mode,live)
        if 'short' in stats:
            compare(main,name+'/short')
        for other in ('memory','aux','latent','recent','local'):
            compare(main,other+('/prefill' if key=='extra' else '/live'))
    if key=='extra' and 'memory/short' in paths:
        compare('memory/short','recent/prefill')
        compare('memory/short','visual')
    leaders = sorted(MODELS,key=lambda n:result['models'][n].get('prefill',result['models'][n]['live'])['ade'])
    result['order_ade'] = leaders
    return result


def report(root,args):
    torch.set_num_threads(4)
    split = args.split
    models = {n:load(root/f'{split}_{n}.pt') for n in MODELS}
    out = dict(split=split,cohorts=audit(root,root.parent/SOURCE),training={})
    for n,model in models.items():
        ck = load(root/f'{n}.pt')
        if model['arm']!=n or ck['arm']!=n or ck['frames']!=24480*128:
            raise ValueError('bad checkpoint')
        out['training'][n] = {k:v for k,v in ck.items() if k not in ('state','history')}
        out['training'][n]['best'] = ck['history'][ck['epoch']-1]
    for key in ('original','extra'):
        data = cohort(root,split,key,models)
        out[key] = data
        print(key,'visual',data['visual']['ade'],'oracle',data['oracle']['ade'])
        for arm in data['order_ade']:
            row = data['models'][arm]
            trial = row.get('prefill',row['live'])
            print(arm,'ADE',trial['ade'],'whole',trial['whole'],'cold',row['live']['ade'])
    out['linear_probe'] = probe(root,split)
    (root/f'{split}-report.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
