"""Score 16 Hz realized view trajectories. Use entire matches as sampling units."""
import numpy as np

from .pro_temperature_report import metrics,per_world,paired
from .pro_duel_report import camera,onsets

EDGES = ([.1,.3,1,2,4,8,16,32,64],[.1,.5,1,2,4,8,16,32,64],
         [.1,.25,.5,1,2,4,8,16,32],[.1,.25,.5,1,2,4,8,16,32],
         [0,1,2,3,4],[.1,.3,.5,.75,.9,.98])
NAMES = ('turn','path','peak','acceleration','reversals','efficiency')


def hist(x):
    return np.stack([np.bincount(np.searchsorted(edges,a),minlength=10)
                     for edges,a in zip(EDGES,x[:,1:].T,strict=True)])


def freq(h):
    return h/h.sum(-1,keepdims=True).clip(min=1)


def tv(h,ref):
    return .5*np.abs(freq(h)-freq(ref)).sum(-1)


def camera_summary(x):
    return dict(n=len(x),median_turn=np.median(x[:,1]),p95_turn=np.percentile(x[:,1],95),
                peak_bins_pct=(100*freq(hist(x)[2])).tolist(),
                p95_peak=np.percentile(x[:,3],95),p95_acceleration=np.percentile(x[:,4],95),
                snap_pct=100*(x[:,3]>20).mean(),reversal_pct=100*(x[:,5]>0).mean(),
                still_pct=100*(x[:,2]<.5).mean(),over_12_pct=100*(x[:,1]>12).mean())


def command_summary(commands,speeds,reference):
    results = {}
    for i,phase in enumerate(('quiet','combat')):
        c = commands[commands[:,0]==i]
        h = reference[reference[:,0]==i]
        # Compare absolute change between adjacent commands inside each group of four
        # with the change across decision boundaries. Zero-speed windows are included.
        results[phase] = dict(n=len(c),peak95=np.percentile(c[:,3],95),
              acceleration95=np.percentile(c[:,4],95),boundary=c[:,7].mean(),inside=c[:,8].mean(),
              boundary_ratio=c[:,7].mean()/c[:,8].mean(),
              mean_tv=tv(hist(c[:,:7]),hist(h[:,:7])).mean())
    if speeds is not None:
        results['onsets'] = dict(n=len(speeds),median=np.median(speeds,axis=0).tolist(),
                                 p90=np.percentile(speeds,90,axis=0).tolist())
    return results


def commands(raw,reference,*,unscoped=False):
    t = raw['trace'].transpose(1,0,2)
    m = raw['actions'][...,:2].transpose(1,0,2,3)
    valid,seen,reset = t[...,12]==4,t[...,7]>0,t[...,17]>0
    if unscoped:
        valid &= raw['truth'][:,:,0,6].T==0
    c = camera(t[...,3:5],seen,valid,reset,m)
    target = raw['truth'][:,:,1:].transpose(1,0,2,3)
    err = np.linalg.norm(target[...,3:5],axis=-1)
    off = ((target[...,2]>0).sum(-1)==1)&((err>=5)&(err<30)&(target[...,2]>0)).any(-1)
    speeds = onsets(m,seen,off,valid,reset)
    return command_summary(c,speeds,reference)


def contact_rows(target,mouse,trigger,valid):
    """Same pinhole approximation for unscoped simulator and demo frames."""
    seen = target[...,2]>0
    one = valid & (seen.sum(-1)==1)
    point = target[one][seen[one]][:,:2]
    goal = np.degrees(np.arctan((point-[160.,120.])/[160.,-160.]))
    motion = mouse[one].sum(1)
    angle = np.linalg.norm(goal,axis=-1)
    gain = angle-np.linalg.norm(goal-motion,axis=-1)
    return np.column_stack((angle,gain,np.linalg.norm(motion,axis=-1),trigger[one]))


def contact_summary(rows):
    result = {}
    for low,high in [(0,2),(2,5),(5,10),(10,20),(20,30),(5,30)]:
        angle,gain,speed,fire = rows[(rows[:,0]>=low)&(rows[:,0]<high)].T
        if len(angle):
            result[f'{low}-{high}'] = dict(n=len(angle),gain=gain.mean(),median_turn=np.median(speed),
                        peak90=np.percentile(speed,90),half_pct=100*(gain>=angle*.5).mean(),
                        toward_pct=100*(gain>0).mean(),fire_pct=100*fire.mean())
    return result


def style(reference,worlds):
    # Equal weight for combat and quiet windows, regardless of encounter frequency.
    result = {}
    counts = []
    ref = []
    for seen in [0,1]:
        h = reference[reference[:,0]==seen]
        selected = [x[x[:,0]==seen] for x in worlds]
        all_x = np.concatenate(selected)
        grouped = np.stack([hist(x) for x in selected])
        counts.append(grouped)
        ref.append(hist(h))
        distances = tv(grouped.sum(0),ref[-1])
        # A second score compares the shape of the turn at matched net amplitude.
        bins = [1,4,12,35]
        by_size = []
        for i in range(len(bins)+1):
            human = h[np.searchsorted(bins,h[:,1])==i]
            model = all_x[np.searchsorted(bins,all_x[:,1])==i]
            if len(human) and len(model):
                by_size.append((len(human),tv(hist(model),hist(human))[2:].mean()))
        weight,d = zip(*by_size,strict=True)
        result['combat' if seen else 'quiet'] = dict(**camera_summary(all_x),
                 tv=dict(zip(NAMES,distances.tolist())),mean_tv=distances.mean(),
                 conditional_tv=np.average(d,weights=weight))
    result['balanced_tv'] = .5*(result['quiet']['mean_tv']+result['combat']['mean_tv'])
    return result,np.stack(counts,1),np.stack(ref)


def aim(t,objects,weapon,det,actions):
    seen = objects[...,2]>0
    count = seen.sum(-1)
    one = count==1
    k = seen.argmax(-1)
    eye = objects[(*np.indices(count.shape),k)]
    err = np.linalg.norm(objects[...,3:5],axis=-1)
    goal = eye[...,3:5]*[-1,1]
    angle = np.linalg.norm(goal,axis=-1)
    projected = np.linalg.norm(goal-actions[...,:2].sum(-2),axis=-1)
    located = np.linalg.norm(eye[...,:2]-det[...,:2],axis=-1)<=8
    trigger = actions[...,9].max(-1)>0
    np.testing.assert_array_equal(trigger,t[...,18]>0)
    np.testing.assert_array_equal(count>0,t[...,7]>0)
    fresh = t[...,17]>0
    prev = -np.diff(t[...,3:5],axis=1,prepend=t[:,:1,3:5])
    prev = (prev+180)%360-180
    valid = ~fresh[:,1:]&(t[:,:-1,12]==4)&(np.abs(t[:,1:,4])<88)
    discrepancy = np.abs((actions[:,:-1,:,:2].sum(-2)-prev[:,1:]+180)%360-180)[valid]
    if np.quantile(discrepancy,.99)>.01:
        raise RuntimeError('action direction or units changed')
    far = one&(angle>=5)&(angle<30)
    aligned = one&(angle<=2)
    reverse = far&located&~fresh&(np.linalg.norm(prev,axis=-1)>=.5)&((prev*goal).sum(-1)<0)
    ready = (weapon[...,1]>0)&(weapon[...,2]<=0)&(weapon[...,3]<=0)
    clock = np.arange(t.shape[1])
    last = np.maximum.accumulate(np.where(count>0,clock,-100),axis=1)
    last_spawn = np.maximum.accumulate(np.where(fresh,clock,0),axis=1)
    clear = (clock-last>16)&(clock-last_spawn>=16)&(t[...,12]==4)&ready
    start = far&(fresh|(clock-np.roll(last,1,axis=1)>16))&(clock<t.shape[1]-8)
    w,f = np.where(start)
    slot = k[w,f]
    ix = w[:,None],f[:,None]+np.arange(9)
    target = *ix,slot[:,None]
    alive = np.ones((len(w),9),bool)
    alive[:,1:] = np.cumsum(fresh[ix][:,1:],axis=-1)==0
    same = alive&seen[target]&(objects[target][...,7]==eye[w,f,7,None])
    acquired = (err[target]<=2)&same
    hit = (t[ix][...,8]>0)&alive
    events = np.stack([np.bincount(w,weights=x,minlength=len(t)) for x in
                      (np.ones(len(w)),acquired.any(1),hit[:,:8].any(1))],axis=1)
    pct = lambda x: float(100*x.mean()) if x.size else None
    return dict(openings=len(w),acquire_250=pct(acquired[:,:5].any(1)),
             acquire_500=pct(acquired.any(1)),damage_500=pct(hit[:,:8].any(1)),
             off_center=int(far.sum()),located=pct(located[far]),turn_toward=pct((projected<angle)[far]),
             correction=float((angle-projected)[far].mean()),reverse_toward=pct((projected<angle)[reverse]),
             aligned=pct(aligned[one]),ready_aligned=int((aligned&ready).sum()),
             scoped_pct=pct(weapon[...,6]>0),fire_clear=pct(trigger[clear]),
             fire_aligned=pct(trigger[aligned&ready]),fire_off=pct(trigger[far&ready])),events


def group_seats(x,seats):
    """Keep simultaneous players together in every paired resample."""
    return x.reshape(-1,seats,*x.shape[1:]).sum(axis=1)


def score(raw,ref,*,parent=False,unscoped=False,seats=1):
    t = raw['trace']
    sizes = {1:(32,64),5:(120,)}
    if (len(t) not in sizes[seats] or t.shape[1:]!=(960,19) or
            not np.isfinite(t).all() or not (t[...,13].sum(1)==1).all()):
        raise ValueError('incomplete evaluation')
    world = per_world(t.reshape(-1,seats,960,19))
    results = metrics(world)
    if 'match_scores' in raw:
        scores,ids = raw['match_scores'],raw['ids']
        mine = np.take_along_axis(scores,ids,axis=1)
        np.testing.assert_array_equal(mine.sum(1),world['kills'])
        if seats==1:
            results['rank'] = float((1+(scores>mine).sum(1)+.5*((scores==mine).sum(1)-1)).mean())
            results['first'] = int((~(scores>mine).any(1)&((scores==mine).sum(1)==1)).sum())
        else:
            ours = mine.sum(1)
            theirs = scores.sum(1)-ours
            results.update(wins=int((ours>theirs).sum()),ties=int((ours==theirs).sum()),
                           losses=int((ours<theirs).sum()),opponent_kills=int(theirs.sum()))
    result,events = (None,None) if parent else aim(t,raw['truth'][:,:,1:],raw['truth'][:,:,0],raw['det'],raw['actions'])
    valid = t[...,12]>0
    if unscoped:
        valid &= raw['truth'][:,:,0,6]==0
    cam = [camera(a[:,None,3:5],a[:,None,7]>0,live[:,None],a[:,None,17]>0)
           for a,live in zip(t,valid,strict=True)]
    style_result,h,hr = style(ref,cam)
    snap = np.array([[(a[:,0]==1).sum(),((a[:,0]==1)&(a[:,3]>20)).sum()] for a in cam])
    if result is not None:
        contact = contact_rows(raw['truth'][:,:,1:],raw['actions'][...,:2],t[...,18],
                               (t[...,12]==4)&(raw['truth'][:,:,0,6]==0))
        result['by_angle'] = contact_summary(contact)
    if seats>1:
        h,snap = group_seats(h,seats),group_seats(snap,seats)
        if events is not None:
            events = group_seats(events,seats)
    return dict(match=results,combat=result,camera=style_result),(world,events,h,hr,snap)


def intervals(arm,base):
    delta = paired(arm[0],base[0])
    out = {k:delta[k] for k in ('kills_min','kd','damage_min','displacement_4s')}
    rng = np.random.default_rng(20261220)
    n = len(arm[1])
    weights = rng.multinomial(n,np.full(n,1/n),size=10000)
    def collect(sample):
        _,events,h,ref,snap = sample
        histograms = (weights@h.reshape(len(h),-1)).reshape(-1,*h.shape[1:])
        distance = tv(histograms,ref)
        counts = weights@events
        turns = weights@snap
        return np.column_stack((distance.mean((1,2)),distance[:,1].mean(1),
                                100*counts[:,1:]/counts[:,:1].clip(min=1),
                                100*turns[:,1]/turns[:,0].clip(min=1)))
    bounds = np.quantile(collect(arm)-collect(base),[.025,.975],axis=0).T
    out.update(zip(('balanced_tv','combat_tv','acquire_500','damage_500','snap_pct'),bounds.tolist(),strict=True))
    return out
