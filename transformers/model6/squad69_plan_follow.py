"""Score the originally issued forecast against that policy's own later motion."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .executor import relative
from .squad66 import STRIDE
from .squad67 import HORIZONS, targets
from .squad69_planner_probe import decode, load, model, positions


def forecasts(z, tr):
    """Same anchors as the BC supervision. Life IDs reject even brief respawns."""
    w, s, t, _ = tr.shape
    live = tr[..., 12] > 0
    fresh = tr[..., 17].bool()
    assert live.all() and fresh[:, :, 0].all()
    assert torch.equal(tr[:, :, :-1, 11] > 0, fresh[:, :, 1:])
    life = fresh.long().cumsum(2)
    start = torch.arange(0, t, STRIDE)
    end = start[:, None] + torch.tensor(HORIZONS)
    ok = (end < t) & (life[:, :, start, None] == life[:, :, end.clamp_max(t-1)])
    pose = tr.new_zeros(w, s, t + max(HORIZONS), 8)
    pose[:, :, :t, :5] = tr[..., :5]
    pose[:, :, :t, 7] = live
    assert z.size(2) == len(start)
    xyz, look, far, available = targets(pose, len(start))
    ok &= available
    observed = torch.cat((xyz[..., :2]*z.new_tensor([95,170,235,280])[:, None],
                          far*z.new_tensor([450,700,900])[:, None]), -2)
    now = pose[:, :, start]
    truth = relative(now.unsqueeze(-2), pose[:, :, end])[..., :2]
    torch.testing.assert_close(observed[ok], truth[ok], atol=1e-3, rtol=1e-5)
    pred, view = positions(z)
    pitch = -now[..., 4].deg2rad()
    held = torch.stack((pitch.cos(), torch.zeros_like(pitch), pitch.sin()), -1)
    # Each endpoint is in the issuing player's original forward/right frame.
    # Averaging distances over the four possible wrong assignments keeps
    # the complete set of living recipients and avoids donor selection noise.
    peer = torch.stack([(pred.roll(i, 1)-truth).norm(dim=-1) for i in range(1,s)]).mean(0)
    prior = (start-4).clamp_min(0)
    history = ((start >= 4) & (life[:, :, prior] == life[:, :, start]))
    velocity = -relative(now, pose[:, :, prior])[..., :2]*4
    coast = velocity.unsqueeze(-2)*(z.new_tensor(HORIZONS)[:, None]/16)
    contact = (tr[..., 7:10] > 0).any(-1).int()
    counts = F.pad(contact.cumsum(-1), (1, 0))
    quiet = (counts[:, :, (end+1).clamp_max(t)] == counts[:, :, start, None])
    return dict(ok=ok, quiet=quiet, pred=pred, truth=truth, peer=peer,
                history=history, coast=coast, view=view, look=look, held=held)


def score(d, quiet_only=False):
    result = {}
    for j, horizon in enumerate(HORIZONS):
        valid = d['ok'][..., j].clone()
        if quiet_only:
            valid &= d['quiet'][..., j]
        pred, truth = (d[k][..., j, :] for k in ('pred', 'truth'))
        error = (pred - truth).norm(dim=-1)
        dist = truth.norm(dim=-1)
        length = pred.norm(dim=-1)
        peer = d['peer'][..., j]
        def mean(x, mask=valid):
            return float(x[mask].double().mean()) if mask.any() else None
        # A heading tolerance only makes sense for nontrivial displacement.
        moving = valid & (dist >= 64)
        same = (pred * truth).sum(-1) > length * dist * 2**-.5
        ahead = truth[..., 0] > dist * 2**-.5
        turns = moving & ~ahead
        straight_error = torch.hypot(truth[..., 0] - length, truth[..., 1])
        history = valid & d['history']
        err_v = (d['coast'][..., j, :]-truth).norm(dim=-1)
        row = dict(n=int(valid.sum()), predicted=mean(length), actual=mean(dist),
                   error=mean(error), median_error=float(error[valid].median()),
                   peer_error=mean(peer), within96=mean(error<=96),
                   closer_than_stay=mean(error < dist), moving_n=int(moving.sum()),
                   heading45_moving=mean(same, moving), within96_moving=mean(error<=96, moving),
                   facing45_moving=mean(ahead, moving),
                   predicts_forward_moving=mean(pred[..., 0] > length * 2**-.5, moving),
                   off_axis_n=int(turns.sum()), heading45_off_axis=mean(same, turns),
                   forward_at_predicted_distance_error=mean(straight_error),
                   history_n=int(history.sum()), velocity_error=mean(err_v, history),
                   error_with_history=mean(error, history),
                   games_better_than_peer=sum(mean(e,m)<mean(p,m) for e,p,m in
                                              zip(error,peer,valid) if m.any()),
                   games_better_than_stay=sum(mean(e,m)<mean(a,m) for e,a,m in
                                              zip(error,dist,valid) if m.any()))
        if j < 4:
            def view_error(v):
                dot = (v*d['look'][..., j, :]).sum(-1)
                return mean(dot.clamp(-1,1).acos().rad2deg())
            row.update(view_error_deg=view_error(d['view'][..., j, :]),
                       hold_view_deg=view_error(d['held']))
        result[str(horizon/16)] = row
    return result


def intervention(net, z, tr, features):
    """Hold the visited states fixed. Only edit what reaches the actor."""
    live, fresh = tr[..., 12] > 0, tr[..., 17].bool()
    d = dict(live=live, fresh=fresh, f=features.float().view(*live.shape,-1))
    alive = live[:, :, ::STRIDE]
    logits, paths = net.candidates(z[..., :128], alive)
    chosen = logits.argmax(-1)
    def pick(option):
        idx = option[:, None, :, None, None, None].expand(-1,5,-1,1,3,2)
        return paths.gather(3, idx).squeeze(3).flatten(-2)
    torch.testing.assert_close(pick(chosen), z[..., 152:], atol=.001, rtol=.001)
    base = decode(net, d, z)
    def axes(p):
        return p[..., 0, 2:8].unflatten(-1,(2,3)).argmax(-1)
    def movement(p):
        # TDM draws each axis independently at temperature 0.7 on tick zero.
        a, b = (p[..., 0, 2:8].unflatten(-1, (2, 3)) / .7).softmax(-1).unbind(-2)
        return a.unsqueeze(-1) * b.unsqueeze(-2)
    prob = movement(base)
    f = torch.arange(live.size(2))
    plan_frame = ((f-1)//STRIDE*STRIDE).clamp_min(0)
    life = fresh.long().cumsum(2)
    active = (f > 0) & (life == life[:, :, plan_frame])
    summary = dict(active=int(active.sum()), total_groups=chosen.numel(),
                   mode_counts=torch.bincount(chosen.flatten(), minlength=3).tolist())
    def compare(other):
        switches = (axes(base)!=axes(other)).any(-1)
        turn = (base[..., :2]-other[..., :2]).sum(-2).norm(dim=-1)
        tv = .5 * (prob - movement(other)).abs().sum((-1, -2))
        return dict(key_flips=int(switches[active].sum()), key_flip=float(switches[active].float().mean()),
                    movement_tv=float(tv[active].mean()),
                    turn_change_deg=float(turn[active].mean()))
    for delta in (1,2):
        alt = z.clone()
        alt[..., 152:] = pick((chosen+delta)%3)
        stats = compare(decode(net, d, alt))
        stats['route_shift_15s'] = float((alt[..., -2:]-z[..., -2:]).norm(dim=-1).mean()*900)
        summary[f'other_route_{delta}'] = stats
    for name, lo, hi in [('near',128,152), ('long',152,158), ('geometry',128,158), ('hidden',0,128)]:
        alt = z.clone()
        alt[..., lo:hi] = 0
        summary['zero_'+name] = compare(decode(net, d, alt))
    summary['no_plan'] = compare(net.act(d['f'], tr.new_zeros(*live.shape, 158),
                                         tr.new_zeros(*live.shape, 1))[0])
    return summary


@torch.no_grad()
def main(args):
    with np.load(args.out / f'bc010_plans_{args.block}.npz') as raw:
        z, tr = (torch.from_numpy(raw[k]) for k in ('plan', 'trace'))
        assert int(raw['exact_decisions']) == tr[..., 0].numel()
    net, step = model(args.root / 'bc010.pt')
    assert step == 4767
    d = forecasts(z,tr)
    features = load(args.out / f'bc010_features_{args.block}.pt')
    result = dict(step=step, block=args.block, matches=len(tr), plans=z[...,0].numel(),
                  all=score(d), quiet=score(d, True), interventions=intervention(net,z,tr,features))
    (args.out / f'bc010_follow_{args.block}.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(result['interventions'])
    for horizon,row in result['all'].items():
        print(horizon, *[round(row[k],2) for k in ('n','predicted','actual','error','peer_error')])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--block', type=int, default=2)
    main(parser.parse_args())
