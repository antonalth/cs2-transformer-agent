"""Paired counterfactuals for a single seat during a static Model 7 match."""
import torch

from .rl_single_cache import decoder
from .single import CHANNELS
from .executor import relative


class Fork:
    """Issue a different plan to one player and simulate the next 8 decisions.

    Called after the command at t. Every path uses the same decoder random
    numbers. No path publishes a new plan or writes to the team planner cache.
    """
    def __init__(self):
        self.rows = []

    def __call__(self,t,env,eye,hud,ctl,rng):
        net,w = ctl.net,env.count
        if not (net.static and net.mode in ('normal','cool') and ctl.age==1 and not any(eye.cfg.steering.values())):
            raise ValueError('fork requires a fresh static plan and unsteered sampling')
        world = net.experiment.worlds
        seat = (world+t//16)%5
        row = 5*world+seat
        forecast = net.experiment.records[-1][0][...,0,:2]
        sep = (forecast-forecast[world,seat,None]).norm(dim=-1)
        donor = sep.masked_fill(~ctl.ready.view(w,5),-1.).argmax(-1)
        # Leave one interval every 15 seconds unchanged as a replay check.
        sham = t%240==0
        if sham:
            donor = seat
        z = ctl.z.clone()
        z[row] = ctl.z[5*world+donor]
        choices = {'swap':z}
        if net.guided and not sham:
            for label,sign in [('left',-1),('right',1)]:
                # A deliberate side-step of 30 units per 250 ms. Leave forward,
                # latent and other players unchanged. The readout is in units / 50.
                z = ctl.z.clone()
                z[row,:,129] = sign*.6
                choices[label] = z
        record = dict(t=torch.full_like(seat,t),seat=seat,donor=donor,
                      sham=torch.full_like(seat,sham,dtype=torch.bool),
                      valid=ctl.ready[row]&~eye.reset[row]&ctl.ready[5*world+donor])
        # Projection, RGB, HUD status and events are overwritten on the next step.
        # Restore the persistent state in place to preserve CUDA graph addresses.
        buffers = [env.worlds,eye.reset,*eye.cache,eye.motion.prev,eye.motion.prev_grid]
        saved = [x.clone() for x in buffers]
        state = rng.get_state()
        for label,plan in choices.items():
            try:
                record[label] = rollout(env,eye,hud,ctl,rng,plan,seat)
            finally:
                for x,y in zip(buffers,saved):
                    x.copy_(y)
                rng.set_state(state)
        if net.guided and sham:
            record['left'] = record['right'] = record['swap']
        self.rows.append(record)

    def save(self):
        return {'fork_'+k:torch.stack([r[k] for r in self.rows],1).cpu().numpy()
                for k in self.rows[0]}


def rollout(env,eye,hud,ctl,rng,plan,seat):
    net,w = ctl.net,env.count
    world = net.experiment.worlds
    row = 5*world+seat
    ready = ctl.ready.clone()
    draw = decoder(eye.cfg)
    out = []
    for j in range(9):
        env.project()
        rows = env.scan(contact=True)
        prior = env.select(rows)
        live = (prior[...,7]>0).flatten()
        fresh = eye.reset.clone()
        ready &= live & ~fresh
        if j<8:
            rgb = env.view()
            hud(rgb,rows[:,:10].repeat_interleave(5,0),env.ids().flatten())
            eye.rgb.copy_(rgb)
            h,x = eye.controls()
            visual = net.visual7(torch.cat((h,x.bfloat16()),-1))
            intent = plan[:,j if net.dense else 0]*ready[:,None]
            p,_ = net.emit(visual,intent,None)
            u = draw(p.split(CHANNELS,-1),rng)
            u.masked_fill_(~live[:,None,None],0)
            keys = u[row,0,2:4]
            ev = env.play(u).view(w,5,8)
            eye.reset.copy_(ev[...,7].flatten()==0)
            env.reset_done()
        else:
            keys = prior.new_zeros(w,2)
        out.append(torch.cat((prior[world,seat,:5],keys,fresh[row,None]),-1))
    return torch.stack(out,1)


def measures(trace,forecast,parts,interval):
    """Match the branch to the unmodified game's poses at t+1 through t+9."""
    tr,plan = torch.as_tensor(trace),torch.as_tensor(forecast)
    data = {k:torch.as_tensor(v) for k,v in parts.items()}
    w = torch.arange(len(tr))[:,None]
    t,seat,donor,sham = (data[k] for k in ('t','seat','donor','sham'))
    origin = tr[w,seat,t]
    raw = tr[w[...,None],seat[...,None],t[...,None]+torch.arange(1,10)]
    own = torch.cat((raw[...,:7],raw[...,17:18]),-1)
    alt = data['swap']
    good = data['valid']&~sham
    # Position and view precede the first command. All paths must start alike.
    for path in ('swap','left','right'):
        if path in data:
            torch.testing.assert_close(data[path][:,:,0,:5],own[:,:,0,:5],atol=1.e-5,rtol=0.)
    def endpoint(path):
        # Censor the movement, never the sample, at a respawn in either world.
        count = (path[...,7].cumsum(-1)==0).sum(-1)
        end = path.gather(2,(count-1).clamp_min(0)[...,None,None].expand(-1,-1,1,8)).squeeze(2)
        return relative(origin,end)[...,:2]
    base = endpoint(own)
    moved = endpoint(alt)
    intended = plan[w,seat,t//8,0,:2]
    target = plan[w,donor,t//8,0,:2]
    diff = target-intended
    sep = diff.norm(dim=-1)
    delta = moved-base
    toward = (delta*diff).sum(-1)/sep.clamp_min(1.e-6)
    flip = (alt[...,:8,5:7]!=own[...,:8,5:7]).any(-1)
    def score(x,mask):
        n = mask.sum(1)
        y = (x*mask).sum(1)/n.clamp_min(1)
        return interval(y[n>0].numpy()) if n.any() else {}
    def subset(use):
        return dict(n=int(use.sum()),games=int(use.any(1).sum()),gap=score(sep,use),
                    toward=score(toward,use),distance=score(delta.norm(dim=-1),use),
                    closer=score((target-base).norm(dim=-1)-(target-moved).norm(dim=-1),use),
                    first_flip=score(flip[...,0].float(),use),any_flip=score(flip.any(-1).float(),use))
    error = (alt[...,:5]-own[...,:5]).abs().amax((-2,-1))
    result = dict(sham_n=int(sham.sum()),sham_peak=float(error[sham].max()),
                  sham_fail=int(((error>1.e-5)|flip.any(-1))[sham].sum()),
                  all=subset(good&(sep>1.e-3)),divergent=subset(good&(sep>=48)))
    if 'left' in data:
        right,left = data['right'],data['left']
        gap = endpoint(right)[...,1]-endpoint(left)[...,1]
        change = (right[:,:,0,5:7]!=left[:,:,0,5:7]).any(-1)
        result['lateral'] = dict(n=int(good.sum()),right_minus_left=score(gap,good),
                                 first_flip=score(change.float(),good))
    return result
