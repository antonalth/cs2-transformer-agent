"""Training-only, context-matched motion examples for Dust II PPO."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

LENGTHS = (4, 16, 64, 240, 960)  # 16 Hz decisions
BANK = Path('/out/dm_human_v1.npz')


def windows(pose, buttons, live, rng=None, cap=2400):
    """Four ordered bins per window. Both domains use changes in realized pose.

    Each live bit validates one transition from pose[t] to pose[t+1].
    No camera counts, simulator internals or absolute time enter the features.
    """
    if pose.shape[:2] != (len(live)+1, live.shape[1]) or buttons.shape != (*live.shape, 3):
        raise ValueError('incompatible trajectory arrays')
    delta = np.diff(pose.astype('f'), axis=0)
    live = live & np.isfinite(delta).all(-1) & (np.linalg.norm(delta[..., :2], axis=-1) <= 32)
    delta[~live] = 0
    dx, dy, dz, yaw, pitch = np.moveaxis(delta, -1, 0)
    yaw = (yaw+180)%360-180
    theta = np.deg2rad(np.where(live, pose[:-1, :, 3], 0))
    c, s = np.cos(theta), np.sin(theta)
    side, forward, primary = np.moveaxis(buttons, -1, 0)
    feat = np.stack((dx/15, dy/15, dz/10, (dx*c+dy*s)/15, (dy*c-dx*s)/15,
                     np.hypot(dx, dy)/15, c, s, pose[:-1,:,4]/18, yaw/10, pitch/6,
                     np.abs(yaw)/10, np.abs(pitch)/6,
                     side != 0, forward != 0, primary), -1).astype('f').clip(-3, 3)
    feat[~live] = 0
    # Float64 avoids different precision at the end of long demo files.
    prefix = np.zeros((len(pose), *feat.shape[1:]), 'd')
    np.cumsum(feat, axis=0, out=prefix[1:])
    bad = np.zeros(pose.shape[:2], 'i')
    np.cumsum(~live, axis=0, out=bad[1:])
    for scale, length in enumerate(LENGTHS):
        t, lane = np.where((bad[length::4] == bad[:-length:4]))
        if rng is not None and len(t) > cap:
            sample = rng.choice(len(t), cap, replace=False)
            t, lane = t[sample], lane[sample]
        t *= 4
        idx = t[:, None] + np.arange(5)*(length//4)
        bins = np.diff(prefix[idx, lane[:, None]], axis=1).astype('f')*(4/length)
        # Match the starting region and whether the primary button was used.
        xy = pose[t, lane, :2]
        ix, iy = (np.floor(xy/768).astype(int)+32).T
        if np.any((ix<0)|(ix>=64)|(iy<0)|(iy>=64)):
            raise ValueError('map coordinates out of bounds')
        context = ((scale*64+ix)*64+iy)*2+(bins[..., -1].sum(1)>0)
        features = np.concatenate((xy/2500, np.eye(len(LENGTHS), dtype='f')[np.full(len(t), scale)], bins.reshape(len(t),64)), axis=1)
        yield t+length-1, lane, context, features.astype('f')


def demo(row):
    from .mixed import native_labels
    with np.load(Path('/archive/scenes')/row['file']) as data:
        if str(data['source_sha256']) != row['sha'] or str(data['map']) != 'de_dust2':
            raise ValueError('wrong recording')
        tick, rd, ids = data['tick'], data['round'], data['steamid']
        p = data['players'].reshape(len(tick),10,9)
        valid = data['valid'].all(-1) & (p[...,7]>0) & (ids!=0)
    ok = valid[1:] & valid[:-1] & (ids[1:]==ids[:-1]) & (p[1:,:,6]==p[:-1,:,6])
    ok &= ((np.diff(tick)==4)&(np.diff(rd)==0))[:,None]
    keys = native_labels(Path('/seven/native'), row['sha'], tick, ids)[1][:-1,...,0]
    buttons = np.stack(((keys>>9)&3, (keys>>3)&3, keys&1), -1)
    rng = np.random.default_rng(int(row['sha'][:16],16))
    examples = list(windows(p[..., :5], buttons, ok, rng))
    return np.concatenate([w[2] for w in examples]), np.concatenate([w[3] for w in examples])


def build():
    index = {r['sha']:r for r in json.loads(Path('/seven/index.json').read_text())}
    held = {r['series'] for r in index.values() if r['split']!='train'}
    with np.load('/out/dm_style_v1_train.npz') as pack:
        rows = [index[k] for k in pack['demos']]
    if any(r['split']!='train' or r['series'] in held for r in rows):
        raise ValueError('held-out human trajectory in training set')
    with ThreadPoolExecutor(5) as pool:
        ctx, feat = (np.concatenate(a) for a in zip(*pool.map(demo, rows)))
    if not np.isfinite(feat).all():
        raise ValueError('invalid demo features')
    order = np.argsort(ctx, kind='stable')
    print(len(rows), 'training demos, windows by duration', np.bincount(ctx//8192))
    temp = BANK.with_suffix('.pending.npz')
    np.savez(temp, demos=[r['sha'] for r in rows], context=ctx[order].astype('i'),
             features=feat[order].astype('f2'))
    temp.replace(BANK)


class MotionPrior:
    """Online discriminator. Score each rollout before learning from it.

    The optimizer and replay are private to a single training rank. Only
    the scalar reward enters GAE. Nothing is loaded by the deployed actor.
    """
    def __init__(self, seed, bank=BANK):
        import torch
        from torch import nn
        with np.load(bank) as data:
            self.ctx, self.pro = data['context'], data['features']
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.net = nn.Sequential(nn.Linear(self.pro.shape[1], 96), nn.SiLU(),
                                     nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 1))
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=.002)
        self.recent = []
        self.rng = np.random.default_rng(seed)

    def state(self):
        return dict(net=self.net.state_dict(), opt=self.opt.state_dict(),
                    recent=self.recent, rng=self.rng.bit_generator.state)

    def restore(self, state):
        self.net.load_state_dict(state['net'])
        self.opt.load_state_dict(state['opt'])
        self.recent = state['recent']
        self.rng.bit_generator.state = state['rng']

    def step(self, raw):
        import torch
        import torch.nn.functional as F
        r = raw['records']
        p = raw['positions']
        u = raw['signals'][...,1:4]
        if 'last_pose' in raw:
            p = np.concatenate((p, raw['last_pose'][None]))
        records = r[:len(p)-1]
        live = (records[...,4]==0) & (records[...,5]==4)
        bonus = np.zeros(r.shape[:2], 'f')
        counts = np.zeros_like(bonus)
        matched, pairs, diagnostics = [], [], []
        for t, lane, ctx, feat in windows(p, u[:len(live)], live):
            lo = self.ctx.searchsorted(ctx)
            hi = self.ctx.searchsorted(ctx, side='right')
            valid = hi-lo >= 8
            matched.append(int(valid.sum()))
            if not valid.any():
                continue
            t, lane = t[valid], lane[valid]
            ix = self.rng.integers(lo[valid], hi[valid])
            pair = torch.from_numpy(np.stack((self.pro[ix].astype('f'), feat[valid]), 1))
            pairs.append(pair)
            if self.recent:
                with torch.no_grad():
                    score = self.net(pair).squeeze(-1)
                    diagnostics.append(score)
                    # Bound saturation and remove the per-duration offset.
                    value = torch.tanh(.5*score[:,1]).numpy()
                    bonus[t,lane] += value-value.mean()
                    counts[t,lane] += 1
        bonus /= counts.clip(min=1)
        if not pairs:
            raise RuntimeError('no matching expert contexts')
        self.recent = self.recent[-3:]+[torch.cat(pairs)]
        pool = torch.cat(self.recent)
        for _ in range(32):
            batch = pool[self.rng.integers(len(pool), size=256)]
            # Small matched noise discourages learning precision differences.
            jitter = torch.from_numpy(self.rng.normal(0,.025,batch.shape).astype('f'))
            pos, neg = self.net(batch+jitter).unbind(1)
            loss = .5*(F.softplus(-pos).mean()+F.softplus(neg).mean())
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1., error_if_nonfinite=True)
            self.opt.step()
        stats = dict(matched=matched, loss=float(loss.detach()))
        if diagnostics:
            pos, neg = torch.cat(diagnostics).unbind(1)
            stats['paired_accuracy'] = float((pos>neg).float().mean())
        return bonus, stats


if __name__ == '__main__':
    build()
