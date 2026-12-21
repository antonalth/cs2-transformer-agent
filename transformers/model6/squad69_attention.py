"""Replay held-out simulator views through G200 and capture the actual attention probabilities.

Run on CPU with the development tensor shards from rl_squad69_data. The saved
frozen patches are expanded from BF16 to FP32. Neither attention read consumes
a plan, so calling Model.features suffices and avoids allocating planner activations.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from .squad69 import LARGE, Model


class Reads(TorchDispatchMode):
    """Observe the two explicit softmax calls without replacing their implementation."""
    def __init__(self):
        super().__init__()
        self.captured = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if func == torch.ops.aten._softmax.default:
            name = {(4, 1201): 'direct', (12, 2, 25): 'regional'}.get(tuple(result.shape[1:]))
            if name:
                if name in self.captured:
                    raise ValueError(f'duplicate {name} attention')
                self.captured[name] = result
        return result


def extract(net, batch, verify=False):
    b, t = batch['fresh'].shape
    inputs = (batch['rgb'], batch['patches'].float(), batch['motion'], batch['fresh'])
    with Reads() as probe:
        features, aux = net.features(*inputs)
    if verify:
        ref, ref_aux = net.features(*inputs)
        torch.testing.assert_close(features, ref)
        torch.testing.assert_close(aux, ref_aux)
    direct, regional = (probe.captured[key] for key in ('direct', 'regional'))
    for weights in (direct, regional):
        torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights[..., 0]))
    # Undo RegionalRead.read's 3 x 4 tile permutation with the two heads kept separate.
    region = regional.reshape(b, t, 3, 4, 2, 5, 5).permute(0, 1, 4, 2, 5, 3, 6)
    region = region.reshape(b, t, 2, 15, 20)
    assert torch.equal(region.reshape(b,t,2,3,5,4,5).permute(0,1,3,5,2,4,6)
                       .reshape_as(regional), regional)
    return dict(direct=direct.reshape(b,t,4,1201), regional=region,
                presence=aux[...,0].reshape(b,t,30,40))


def summarize(direct, region, labels, shard):
    """Match eye points to cell centers. Shuffle against the other seed of the same jitter kind."""
    valid = labels[..., 2] > 0
    count = valid.sum(1)
    n = len(count)
    # The simulator labels projected eyes, not segmentation masks or bounding boxes.
    idx = np.arange(n)
    x, y = labels[idx, valid.argmax(1), :2].T
    px, py = (x // 16).astype(int), (y // 16).astype(int)
    patch = region[idx, :, py, px]
    peaks = direct[..., :-1].argmax(2)
    null = direct[..., -1]
    cell = np.arange(1200)
    near = np.zeros((n,1200), dtype=bool)
    for j in range(valid.shape[1]):
        active = valid[:, j]
        dx = cell[None, :] % 40 * 8 + 4 - labels[active, j, 0, None]
        dy = cell[None, :] // 40 * 8 + 4 - labels[active, j, 1, None]
        near[active] |= dx**2 + dy**2 <= 16**2
    hit = near[idx[:,None], peaks]
    beats_null = direct[..., :-1].max(-1) > null
    mass = (direct[..., :-1] * near[:,None]).sum(2)
    top_patch = region.reshape(n,2,-1).argmax(-1)
    radar = ((top_patch % 20 < 3) & (top_patch // 20 < 3))
    def avg(a):
        return a.mean(0).tolist()
    results = {}
    for name, mask in [('no_enemy', count==0), ('all_visible', count>0), ('multiple', count>1),
                       ('single', count==1), ('off_center', (count==1) & (np.hypot(x-160,y-120)>32))]:
        row = dict(n=int(mask.sum()), null=avg(null[mask]),
                   all_same_peak=float((peaks[mask] == peaks[mask,:1]).all(1).mean()),
                   top_patch_over_radar=avg(radar[mask]))
        if name != 'no_enemy':
            row.update(peak_hit=avg(hit[mask]), hit_over_null=avg((hit & beats_null)[mask]),
                       near_mass=avg(mass[mask]))
        if name in ('single','off_center'):
            # Exact expectation over all unmatched frames in the paired shard.
            # Cross-pair the two unperturbed and the two perturbed simulator seeds.
            shuffled_hit, shuffled_patch = [], []
            for part in range(4):
                first = mask & (shard == part)
                other = mask & (shard == (part ^ 2))
                freqs = np.stack([np.bincount(q, minlength=1200) for q in peaks[other].T])
                shuffled_hit.append(near[first] @ (freqs.T / other.sum()))
                shuffled_patch.append(region[other].mean(0)[:,py[first],px[first]].T)
            row.update(region_eye=avg(patch[mask]), mismatched_eye=avg(np.vstack(shuffled_patch)),
                       mismatched_peak=avg(np.vstack(shuffled_hit)))
        results[name] = row
    return results


def report(out):
    shards = [np.load(out / f'attention_{i}.npz') for i in range(4)]
    def cat(key):
        return np.concatenate([a.reshape(-1, *a.shape[3:]) for a in (s[key] for s in shards)])
    if not (cat('ticks') > 0).all():
        raise ValueError('expected only active views')
    for i, s in enumerate(shards):
        source = s['source']
        if not ((source[:, 0] == 690100+i) & (source[:, 3] == i%2)).all():
            raise ValueError('unexpected development seeds')
    shard = np.concatenate([np.full(s['ticks'].size,i) for i,s in enumerate(shards)])
    stats = summarize(cat('direct'),cat('regional'),cat('labels'),shard)
    (out / 'summary.json').write_text(json.dumps(stats, indent=2)+'\n')


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    ck = torch.load(args.checkpoint, weights_only=True, map_location='cpu', mmap=True)
    if ck['arm'] != LARGE or not ck['full']:
        raise ValueError('expected a full G200 checkpoint')
    with torch.device('meta'):
        net = Model(LARGE)
    net.load_state_dict(ck['net'], strict=True, assign=True)
    net.eval()
    print(ck['arm'], ck['step'], ck['seen'], ck['index'])
    for shard in range(4):
        data = torch.load(args.data / f'dev_native_{shard}.pt', weights_only=True,
                          map_location='cpu', mmap=True)
        stored = []
        for i in range(len(data['fresh'])):
            batch = {key: data[key][i] for key in ('rgb', 'patches', 'motion', 'fresh')}
            if not batch['fresh'][:,0].all():
                raise ValueError('expected independent development clips')
            stored.append(extract(net, batch, verify=i==0))
        arrays = {key:torch.stack([item[key] for item in stored]).numpy() for key in stored[0]}
        arrays.update({key:data[key].numpy() for key in ('labels','fresh','ticks')})
        arrays.update(source=np.asarray(data['source'], dtype=np.int64), step=ck['step'],
                      seen=ck['seen'], manifest=ck['index'])
        np.savez(args.out / f'attention_{shard}.npz', **arrays)
        print(shard, 'complete', arrays['direct'].shape,
              'mean null', arrays['direct'][...,-1].mean((0,1,2)))
    report(args.out)


if __name__ == '__main__':
    main()
