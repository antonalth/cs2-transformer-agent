"""Series-paired uncertainty and motion checks for the closed-loop executor trials."""
import json
import numpy as np
import torch

from .executor import ARMS, CADENCE, STEPS, wrap, Executor, dataset, score, relative
from .executor_data import read


def summary(row,ref):
    dist, yaw = row['dist'], row['yaw']
    both = (dist<=128)&(yaw<=25)
    view = torch.cat((ref[:,:1,3:],row['pose'][...,3:5]),1)
    delta = wrap(view.diff(dim=1))
    actual = wrap(ref[:,:STEPS+1,3:5].diff(dim=1))
    travel = ref[:,:STEPS+1,:2].diff(dim=1).norm(dim=-1).sum(1)>=128
    change = delta.diff(dim=1).norm(dim=-1)
    small = delta.unflatten(1,(-1,CADENCE))
    net, length = small.sum(2).norm(dim=-1), small.norm(dim=-1).sum(2)
    use = (net>1)&(net<=4)
    metrics = dict(ade=dist.mean(), fde=dist[:,-1].mean(), median_ade=dist.mean(1).median(),
                   moving_ade=dist[travel].mean(),moving_whole=both[travel].all(1).float().mean(),
                   half=dist[:,0].mean(),two=dist[:,3].mean(), yaw=yaw.mean(),
                   pitch=row['pitch'].mean(), donor=row['donor_dist'].mean(),
                   whole=both.all(1).float().mean(), final=both[:,-1].float().mean(),
                   changed_keys=row['keys'].mean(),first_keys=row['first_keys'].mean(),
                   first_mouse=row['first_mouse'].mean(), distance=row['distance'].mean(),
                   angle_rate=delta.norm(dim=-1).sum(1).mean()/4,
                   angle_error=(delta-actual).norm(dim=-1).mean(),
                   yaw16=wrap(view[:,1:,0]-ref[:,1:STEPS+1,3]).abs().mean(),
                   large_changes=(change>15).float().mean(),
                   direct=(net[use]>.9*length[use]).float().mean() if use.any() else None)
    return {k:round(float(v),5) if v is not None else None for k,v in metrics.items()} | {
        'early_stop':int((row['ticks']<STEPS*4).sum()) if 'ticks' in row else 0}


def bootstrap(groups):
    # Resample whole series, preserving the pairing of every run within one.
    _, ids = np.unique(groups,return_inverse=True)
    n = ids.max()+1
    draws = np.random.default_rng(6255).multinomial(n,np.full(n,1/n),size=10000)
    denom = draws@np.bincount(ids)
    def interval(x,y):
        diff = (x-y).numpy()
        est = draws@np.bincount(ids,weights=diff)/denom
        return [round(float(z),3) for z in [diff.mean(),*np.quantile(est,[.025,.975])]]
    return interval


def paths(pack, ref, other):
    """Local right/forward paths for paired inspection. No map state is exported."""
    def trace(p,q):
        return relative(p[:,:1],q[:,:, :5])[...,[1,0]].round().int().tolist()
    result = dict(human=trace(ref,ref[:,4:STEPS+1:4]), donor=trace(other,other[:,4:STEPS+1:4]))
    for mode in ('correct','shuffled','suffix','far','wrong_rgb','single','noisy'):
        result[mode] = trace(ref,pack['results'][mode]['pose'][:,3::4])
    return result


def report(root,args):
    torch.set_num_threads(4)
    split = args.split
    check = lambda path:torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    names = [a for a in ARMS if (root/f'{split}_{a}.pt').exists()]
    if 'visual' not in names:
        raise ValueError('missing visual control')
    held = read(root,split,'cpu')
    data = dataset(held)
    control = check(root/f'{split}_visual.pt')
    index = control['index']
    series = [held['names'][i][0] for i in index]
    ci = bootstrap(series)
    ref = held['pose'][index]
    out = dict(split=split, starts=len(index),series=len(set(series)),
               digests=control['digests'],models={}, baselines={})
    out['travelling'] = int((ref[:,:STEPS+1,:2].diff(dim=1).norm(dim=-1).sum(1)>=128).sum())
    out['human_angle_rate'] = float(wrap(ref[:,:STEPS+1,3:5].diff(dim=1)).norm(dim=-1).sum(1).mean()/4)
    vals, noisy, success = {}, {}, {}
    for name in names:
        pack = check(root/f'{split}_{name}.pt')
        for k in ('index','donor'):
            torch.testing.assert_close(control[k],pack[k])
        if pack['digests']!=control['digests']:
            raise ValueError('mismatched simulator state')
        rows = pack['results']
        if args.arm==name:
            samples = paths(pack,ref,held['pose'][pack['donor']])
            (root/f'{split}-{name}-paths.json').write_text(json.dumps(samples,separators=(',',':')))
        model = check(root/f'{name}.pt')
        net = Executor(name).eval()
        net.load_state_dict(model['state'])
        stats = {k:summary(v,ref) for k,v in rows.items()}
        if name=='visual':
            for key in ('linear','idle','replay'):
                out['baselines'][key] = stats.pop(key)
        base = rows['correct']
        vals[name] = base['dist'].mean(1)
        noisy[name] = rows['noisy']['dist'].mean(1)
        success[name] = ((base['dist']<=128)&(base['yaw']<=25)).all(1).float()
        if name=='visual' and any(v['changed'].any() for k,v in rows.items()
                                  if k in stats and k!='wrong_rgb'):
            raise RuntimeError('visual arm responds to plans')
        if name in ('plan','blindbias') and rows['wrong_rgb']['changed'].any():
            raise RuntimeError('plan arm responds to images')
        for k,after in [('suffix',1),('far',4)]:
            if max(ARMS[name],default=0)<=after and rows[k]['changed'].any():
                raise RuntimeError(f'{name} uses masked waypoints')
        item = dict(frames=model['frames'],epochs=model['epochs'],steps=model['steps'],
                    parameters=model['params'],fit_s=model['history'][-1]['elapsed'],
                    knots_s=[x*.5 for x in ARMS[name]],offline=score(net,data),closed=stats,
                    vs_correct={k:ci(rows[k]['dist'].mean(1),vals[name]) for k in stats if k!='correct'})
        out['models'][name] = item
        print(name,*[round(stats[k]['ade'],2) for k in
            ('correct','shuffled','suffix','far','single','wrong_rgb','noisy')],
            'yaw',stats['correct']['yaw'],'whole',stats['correct']['whole'])
    for name,item in out['models'].items():
        for label,metric in [('paired',vals),('paired_noisy',noisy),('paired_whole',success)]:
            item[label] = {other:ci(metric[name],metric[other]) for other in metric if other!=name}
    (root/f'{split}-report.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
