"""Audit matched worlds, player motion and camera behavior against held-out team demos."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .slow_report import load
from .squad65 import ARMS

KINDS = ('dm','late','full')


def divide(x,y):
    return float(x/max(y,1))


def count_bins(values,edges):
    return np.bincount(np.searchsorted(edges,values),minlength=len(edges)+1)


def motion(pose,keys,alive,fresh,valid):
    """Same 16 Hz realized view and motion on both sources. Never bridge lives."""
    pair = alive[:,:-1] & alive[:,1:] & ~fresh[:,1:]
    eligible = valid & (keys<3).all(-1)
    switch = (keys[:,1:]!=keys[:,:-1]).any(-1)
    keypair = pair & eligible[:,:-1] & eligible[:,1:]
    triple = keypair[:,:-1] & keypair[:,1:]
    back = switch[:,:-1] & (keys[:,:-2]==keys[:,2:]).all(-1)
    diff = np.diff(pose,axis=1)
    delta = (diff[...,3:5]+180)%360-180
    speed = np.linalg.norm(diff[...,:2],axis=-1)
    angle = np.linalg.norm(delta,axis=-1)
    valid2 = pair[:,:-1] & pair[:,1:]
    accel = np.linalg.norm(np.diff(delta,axis=1),axis=-1)
    xy = pose[...,:2]
    # One half-second window every quarter second. Distance and camera path
    # reflect the observed position and orientation, independent of input scales.
    def windows(length,stride):
        ix,t = np.where(np.lib.stride_tricks.sliding_window_view(pair,length,1)[:,::stride].all(-1))
        return ix[:,None], t[:,None]*stride+np.arange(length)
    i,t = windows(8,4)
    turn = np.linalg.norm(delta[i,t].sum(1),axis=-1)
    arc = angle[i,t].sum(1)
    small = (turn>1)&(turn<=4)
    i4,t4 = windows(64,16)
    d = speed[i4,t4].sum(1)
    offset = np.linalg.norm(xy[i4[:,0],t4[:,-1]+1]-xy[i4[:,0],t4[:,0]],axis=-1)
    moving = d>=128
    efficiency = offset[moving]/d[moving]
    cells = np.floor(xy[i4,t4]/192).astype(int)
    ids = np.sort(cells[...,0]*128+cells[...,1],axis=1)
    coverage = 1+(np.diff(ids,axis=1)!=0).sum(1)
    # Nearest active teammate, excluding frames with a single survivor.
    dist = np.linalg.norm(xy[:,None]-xy[None],axis=-1)
    ok = alive[:,None]&alive[None]&~np.eye(5,dtype=bool)[:,:,None]
    nearest = np.where(ok,dist,np.inf).min(1)
    nearest = nearest[np.isfinite(nearest)]
    return dict(pairs=pair.sum(),keypairs=keypair.sum(),changes=(keypair&switch).sum(),
                triples=triple.sum(),reverts=(triple&back).sum(),camera=angle[pair].sum(),
                jerk_samples=valid2.sum(),accel=accel[valid2].sum(),
                spin=((angle>20)&pair).sum(),distance=speed[pair].sum(),stopped=(speed[pair]<1).sum(),
                small=small.sum(),direct=(small&(turn>.9*arc)).sum(),large=(turn>35).sum(),
                windows=len(turn),paths=len(d),moving=len(efficiency),efficiency=efficiency.sum(),
                retrace=(efficiency<.25).sum(),coverage=coverage.sum(),near=len(nearest),
                spacing=nearest.sum(),cluster=(nearest<128).sum(),
                camera_hist=count_bins(arc,[.5,1,2,4,8,16,32,64,128]),
                move_hist=count_bins(speed[i,t].sum(1),[2,10,25,50,75,100,125]),
                key_hist=count_bins(switch[i,t][keypair[i,t].all(1)].sum(1),np.arange(8)))


def aggregate(rows):
    return {k:np.sum([r[k] for r in rows],axis=0,dtype=np.float64) for k in rows[0]}


def summarize(x,ref):
    def ratio(a,b,scale=1):
        return scale*divide(x[a],x[b])
    def tv(k):
        return float(np.abs(x[k]/max(x[k].sum(),1)-ref[k]/max(ref[k].sum(),1)).sum()/2)
    hist = {k:(x[k]/max(x[k].sum(),1)).tolist() for k in ('move_hist','camera_hist','key_hist')}
    return dict(distributions=hist,reversals_s=ratio('reverts','triples',16),changes_s=ratio('changes','keypairs',16),
                camera_deg_s=ratio('camera','pairs',16),camera_step_change=ratio('accel','jerk_samples'),
                snaps_min=ratio('spin','pairs',960),speed=ratio('distance','pairs',16),
                stopped_pct=ratio('stopped','pairs',100),direct_pct=ratio('direct','small',100),
                big_turn_pct=ratio('large','windows',100),path_efficiency=ratio('efficiency','moving'),
                retrace_pct=ratio('retrace','moving',100),cells_4s=ratio('coverage','paths'),
                nearest=ratio('spacing','near'),cluster_pct=ratio('cluster','near',100),
                camera_tv=tv('camera_hist'),distance_tv=tv('move_hist'),key_tv=tv('key_hist'),
                halfseconds=int(x['windows']),paths=int(x['paths']))


def human(cache):
    rows = []
    for rank in range(4):
        shard = load(cache/f'test{rank}.pt')
        for pose,a,v in zip(shard['pose'].numpy(),shard['action'].numpy(),shard['valid'].numpy()):
            live = pose[:,:len(v[0]),7]>0
            rows.append(motion(pose[:,:live.shape[1],:5],a[:,:,0,2:4],live,np.zeros_like(live),v))
    return aggregate(rows)


def match(z,kind):
    live = z[...,12]>0
    m = motion(z[...,:5],z[...,5:7],live,z[...,17]>0,live)
    # The simulator can award a defensive clock win without an elimination.
    k,d = int(z[...,10].sum()),int(z[...,11].sum())
    short = live.sum(0)<5
    info = dict(kills=k,deaths=d,damage=float(z[...,8].sum()),seconds=float(z[...,12].sum()/64),
                side=int(z[0,0,16]),own_start=int(live[:,0].sum()),reason=int(z[0,:,15].sum()),
                win=int(k>d if kind=='dm' else z[0,:,14].sum()>0),seen=int((z[...,7]>0).any(1).sum()),
                short_kills=int(z[:,short,10].sum()),short_seconds=float(z[:,short,12].sum()/64))
    return m,info


def result(infos):
    k,d = sum(p['kills'] for p in infos),sum(p['deaths'] for p in infos)
    sec = sum(p['seconds'] for p in infos)
    return dict(worlds=len(infos),wins=sum(p['win'] for p in infos),kills=k,deaths=d,
                active_seats=sum(p['own_start'] for p in infos),seats_with_sighting=sum(p['seen'] for p in infos),
                kd=divide(k,d),kpm=divide(60*k,sec),dpm=divide(60*d,sec),
                player_minutes=sec/60,damage_min=divide(60*sum(p['damage'] for p in infos),sec),
                seconds_short=sum(p['short_seconds'] for p in infos),
                kills_short=sum(p['short_kills'] for p in infos),
                clock_wins=sum(p['win'] and p['reason']==4 for p in infos),
                sides=[dict(games=sum(p['side']==s for p in infos),
                            wins=sum(p['side']==s and p['win'] for p in infos)) for s in (0,1)])


def compare(first,second):
    rng = np.random.default_rng(6505)
    ix = rng.integers(len(first),size=(10000,len(first)))
    def samples(rows):
        a = np.array([[p['kills'],p['deaths'],p['seconds'],p['win']] for p in rows])
        k,d,t,w = a[ix].sum(1).T
        return np.stack((k/np.maximum(d,1),60*k/t,100*w/len(first)),axis=1)
    bounds = np.percentile(samples(first)-samples(second),[2.5,97.5],axis=0)
    return dict(zip(('kd','kpm','win_pp'),bounds.T.tolist()))


@torch.no_grad()
def probe(path):
    """Fixed held-out simulator states from 6.4, no grouped teammate context."""
    from .single import Single
    from .squad65 import Squad
    src = load(Path('/out/single64_run/6.pt'))
    old = Single(src['arm'])
    old.load_state_dict(src['net'])
    old.eval()
    files = sorted(Path('/out/single64_teacher').glob('teacher*.pt'))
    assert len(files)==12
    data = [load(p) for p in files]
    h,x,fresh,teacher = (torch.cat([r[k][-4:] for r in data]) for k in ('h','local','fresh','target'))
    old_out = old(h,x,fresh)[0]
    net_input = torch.cat((h,x),-1)
    results = {}
    def score(p):
        # The fifth index after the first eight columns is the primary interaction.
        intent = (p[...,13]/.7).sigmoid().mean(-1)
        ref = (teacher[...,13]/.7).sigmoid().mean(-1)
        return dict(active=float(intent.mean()),on_reference=float(intent[ref>.5].mean()),
                    camera_delta=float((p[...,:2]-old_out[...,:2]).abs().mean()),
                    travel=float(p[...,:2].norm(dim=-1).mean()*64))
    results['6.4'] = score(old_out)
    results['D'] = score(teacher)
    for arm in ARMS:
        net = Squad(arm,src['net']).eval()
        for stage in ['init','bc','ppo']:
            if stage!='init':
                source = path/arm/(stage+'.pt')
                if not source.exists():
                    continue
                ck = load(source)
                net.load_state_dict(ck['net'])
            y = net(net_input[:,None],torch.ones_like(fresh[:,None]),fresh[:,None],comm=False)[0]
            results[arm+'_'+stage] = score(y[:,0])
    return results


@torch.no_grad()
def initial_accuracy(cache):
    """Evaluate the original checkpoint and the new architecture before training."""
    from .single import Single
    from .squad65 import Squad, CHANNELS
    checkpoint = load(Path('/out/single64_run/6.pt'))
    old = Single(checkpoint['arm'])
    old.load_state_dict(checkpoint['net'])
    old.eval()
    initial = Squad('solo_base',checkpoint['net']).eval()
    counts = np.zeros(3)
    for rank in range(4):
        examples = load(cache/f'test{rank}.pt')
        for x,a,v in zip(*(examples[k].split(10) for k in ('features','action','valid'))):
            feats = x.flatten(0,1)
            p = old(feats[...,:512],feats[...,512:].float())[0].unflatten(0,(len(x),5))
            y = initial(x,torch.ones_like(v))[0]
            ref = a[...,0,2:4]
            mask = v & (ref<3).all(-1)
            counts[0] += int(mask.sum())
            for i,out in enumerate((p,y)):
                guess = torch.stack([b[...,0,:].argmax(-1) for b in out.split(CHANNELS,-1)[1:3]],-1)
                counts[i+1] += int(((guess==ref).all(-1)&mask).sum())
    return dict(frames=int(counts[0]),old=counts[1]/counts[0],before_fit=counts[2]/counts[0])


@torch.no_grad()
def forecasts(root,cache,stage):
    """Compare living future poses to the current pose, with the same masks for both."""
    from .squad65 import Squad, labels, REGIONS
    from .slow import decode
    import torch.nn.functional as F
    result = {}
    for arm in ARMS:
        net = Squad(arm).eval()
        net.load_state_dict(load(root/arm/(stage+'.pt'))['net'])
        for comm in ([True,False] if net.connected else [True]):
            sums = {}
            def measure(name,observation,ok):
                part = sums.setdefault(name,[0.,0])
                part[0] += float(observation[ok].double().sum())
                part[1] += int(ok.sum())
            for rank in range(4):
                shard = load(cache/f'test{rank}.pt')
                for x,pose in zip(shard['features'].split(10),shard['pose'].split(10)):
                    live = pose[:,:,:x.size(2),7]>0
                    _,_,z = net(x,live,comm=comm)
                    pred = net.forecast(z)
                    rel,gaze,area,ok = labels(pose,z.size(2))
                    if net.rich:
                        raw = pred[...,:48].unflatten(-1,(8,6))
                        point = raw[...,7,:2]*280
                        f = pred[...,48:].unflatten(-1,(4,REGIONS))
                        for k,sec in enumerate((5,10,20,30)):
                            good = ok[...,8+k]
                            err = F.cross_entropy(f[...,k,:].reshape(-1,REGIONS),
                                                  area[...,k].flatten(),reduction='none')
                            measure(f'location_{sec}s_nll',err.view_as(good),good)
                            measure(f'location_{sec}s_acc',f[...,k,:].argmax(-1)==area[...,k],good)
                        pitch = -pose[:,:,:x.size(2):16,4].deg2rad()
                        initial = torch.stack((pitch.cos(),torch.zeros_like(pitch),pitch.sin()),-1)
                        for k in (1,3,7):
                            for name,est in [('plan',F.normalize(raw[...,k,3:],dim=-1)),('still',initial)]:
                                angle = (est*gaze[...,k,:]).sum(-1).clamp(-1,1).acos().rad2deg()
                                measure(f'{name}_view_{(k+1)*250}ms',angle,ok[...,k])
                    else:
                        point = decode(pred[...,:14])[...,9:11]
                    target = rel[...,7,:2]
                    measure('plan_distance_2s',(target-point).norm(dim=-1),ok[...,7])
                    measure('still_distance_2s',target.norm(dim=-1),ok[...,7])
            result[arm+('' if comm else '_alone')] = {k:dict(value=divide(*v),n=v[1]) for k,v in sums.items()}
    return result


def donor_indices(mask):
    """Permute active peers across examples at each refresh, preserving all masks."""
    order = (~mask).int().argsort(dim=0,stable=True)
    count = mask.sum(0).clamp_min(1)
    idx = torch.arange(len(mask))[:,None,None]
    source = order.gather(0,(idx+count//2)%count)
    return torch.empty_like(order).scatter_(0,order,source)


@torch.no_grad()
def communication(root,cache,stage):
    """Does the content of other players' messages help beyond a team-mode cue?"""
    from .squad65 import Squad
    result = {}
    for arm in ARMS[2:]:
        net = Squad(arm).eval()
        net.load_state_dict(load(root/arm/(stage+'.pt'))['net'])
        counts = torch.zeros(3,3,dtype=torch.float64)
        for rank in range(4):
            shard = load(cache/f'test{rank}.pt')
            keys = ('features','pose','action','valid')
            for x,pose,a,v in zip(*(shard[k].split(16) for k in keys)):
                live = pose[:,:,:x.size(2),7]>0
                donors = donor_indices(live[:,:,::16].transpose(1,2))
                def replace(module,args,out):
                    q,kv = out.split((64,128),-1)
                    return torch.cat((q,kv.gather(0,donors[...,None].expand_as(kv))),-1)
                ref = a[...,0,2:4]
                use = v & (ref<3).all(-1) & (live.sum(1,keepdim=True)>1)
                for j,mode in enumerate(('own','alone','swap')):
                    hook = net.exchange.register_forward_hook(replace) if mode=='swap' else None
                    params = net(x,live,comm=mode!='alone')[0]
                    if hook is not None:
                        hook.remove()
                    logits = params[...,0,2:8].unflatten(-1,(2,3))
                    acc = (logits.argmax(-1)==ref).all(-1)
                    ce = -logits.log_softmax(-1).gather(-1,ref.long().clamp(0,2)[...,None]).sum((-1,-2))
                    counts[j] += torch.stack((use.sum(),acc[use].sum(),ce[use].double().sum()))
        result[arm] = {k:dict(frames=int(n),accuracy=float(hit/n),loss=float(loss/n))
                       for k,(n,hit,loss) in zip(('own','alone','swap'),counts)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--cache',default='squad65data')
    parser.add_argument('--probe',action='store_true')
    parser.add_argument('--forecasts',choices=('bc','ppo'))
    parser.add_argument('--communication',choices=('bc','ppo'))
    parser.add_argument('--initial',action='store_true')
    parser.add_argument('--seed',type=int,default=650101)
    parser.add_argument('--labels',nargs='*',default=['ppo'])
    parser.add_argument('--kinds',nargs='+',choices=KINDS,default=KINDS)
    parser.add_argument('--second',help='optional separate anchored run for the matched comparison')
    parser.add_argument('--retained',help='optional run with same-frame retention')
    args = parser.parse_args()
    root = Path('/out')/args.name
    if args.initial:
        scores = initial_accuracy(Path('/out')/args.cache)
        (root/'initial.json').write_text(json.dumps(scores,indent=2,allow_nan=False))
        print(scores)
        return
    if args.communication:
        scores = communication(root,Path('/out')/args.cache,args.communication)
        (root/'communication.json').write_text(json.dumps(scores,indent=2,allow_nan=False))
        print(scores)
        return
    if args.forecasts:
        scores = forecasts(root,Path('/out')/args.cache,args.forecasts)
        path = root/f'forecast_{args.forecasts}.json'
        path.write_text(json.dumps(scores,indent=2,allow_nan=False))
        print(path)
        return
    if args.probe:
        scores = probe(root)
        print(json.dumps(scores,indent=2))
        (root/'probe.json').write_text(json.dumps(scores,indent=2,allow_nan=False))
        return
    ref = human(Path('/out')/args.cache)
    report = dict(human=summarize(ref,ref),cases={},train={},intervals={})
    print('HELD OUT',report['human'])
    for arm in ARMS:
        folder = root/arm
        row = dict(bc=json.loads((folder/'test.json').read_text()),data=load(folder/'bc.pt')['train'])
        if (folder/'ppo.pt').exists():
            trained = load(folder/'ppo.pt')
            row['rl'] = trained['history']
            orig = load(folder/'bc.pt')['net']
            row['change'] = {name:float(torch.cat([(v-orig[k]).flatten()
                                              for k,v in trained['net'].items() if k.startswith(name+'.')]).norm())
                             for name in ('slow','adapter','action','value','exchange')}
        report['train'][arm] = row
    if args.second:
        report['second'] = {a:json.loads((root.parent/args.second/a/'test.json').read_text()) for a in ARMS}
    if args.retained:
        report['retained'] = {a:json.loads((root.parent/args.retained/a/'test.json').read_text()) for a in ARMS}
    for source in (args.name,args.second,args.retained):
        if source:
            path = root.parent/source
            report.setdefault('diagnostics',{})[source] = {
                file.stem:json.loads(file.read_text())
                for file in (path/'forecast_ppo.json',path/'probe.json',path/'communication.json',path/'initial.json')
                if file.exists()}
    for i,kind in enumerate(KINDS):
        if kind not in args.kinds:
            continue
        cases = report['cases'][kind] = {}
        start = None
        stages = [(root,s,s) for s in args.labels]
        if args.second:
            stages.append((root.parent/args.second,'bc','anchor'))
        if args.retained:
            stages.append((root.parent/args.retained,'bc','retain'))
        for folder,stage,tag in stages:
            for arm in ARMS:
                file = folder/arm/f'{stage}_{kind}_{args.seed+i}.npz'
                if not file.exists():
                    if stage in ('bc','ppo'):
                        raise FileNotFoundError(file)
                    continue
                with np.load(file) as s:
                    if start is None:
                        start = s['start'].copy()
                    np.testing.assert_array_equal(start,s['start'])
                    trace,details = s['trace'],json.loads(str(s['info']))
                if len(trace)!=len(start) or not np.isfinite(trace).all():
                    raise ValueError('bad trace')
                rows,worlds = zip(*(match(z,kind) for z in trace))
                key = {'reference':'6.4','oldhud':'6.4_oldhud'}.get(stage,arm+'_'+tag)
                info = result(worlds)
                if info['kills']!=details['kills'] or info['deaths']!=details['deaths']:
                    raise ValueError('score mismatch')
                if kind!='dm' and (info['wins']!=details['wins'] or not all(
                        p['reason'] in (1,2,3,4) for p in worlds)):
                    raise ValueError('outcome mismatch')
                info.update(summarize(aggregate(rows),ref))
                cases[key] = dict(metrics=info,worlds=worlds,details=details)
                print(kind,key,info)
        ci = report['intervals'][kind] = {}
        for key in cases:
            for other in ['6.4',key+'_alone',key.replace('_anchor','_ppo'),key.replace('_retain','_anchor'),
                          'solo_base_ppo','solo_base_anchor','solo_base_retain']:
                if key in cases and other in cases and key!=other:
                    ci[key+' vs '+other] = compare(cases[key]['worlds'],cases[other]['worlds'])
    (root/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    from .squad65_chart import chart
    for kind,cases in report['cases'].items():
        if cases:
            (root/f'{kind}.svg').write_text(chart(report['human'],cases,kind))


if __name__=='__main__':
    main()
