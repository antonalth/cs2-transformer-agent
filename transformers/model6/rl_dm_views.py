"""Choose nonoverlapping highlight and full-game POVs and verify their offline replays."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .rl_dm_score import main as simulate
from .rl_suite import digest
from .round_policy import checkpoint_path

OUT = Path('/out')
FRAMES = 960
LENGTH = 96


def events(log, lane):
    victim = log['eliminations'][:, lane]
    seat = int(log['outcome'][lane, 6])
    rec = log['records'][:, lane]
    if len(rec) != FRAMES or log['outcome'][lane, 1] != 1:
        raise ValueError('incomplete match')
    t, dead = np.nonzero((victim != 0) & (victim != 31))
    owner = victim[t, dead].astype(int)-1
    scoreboard = np.zeros_like(victim, dtype=int)
    valid = dead != owner
    np.add.at(scoreboard, (t[valid], owner[valid]), 1)
    np.testing.assert_array_equal(scoreboard[:, seat], rec[:, 3])
    np.testing.assert_array_equal(victim[:, seat] > 0, rec[:, 4] > 0)
    top = int(np.delete(scoreboard.sum(0), seat).max())
    return rec[:, 3:5].astype(int), top


def plan(reference, folder):
    config = json.loads((reference/'run.json').read_text())
    seeds = config['seeds']
    if (len(seeds) != 8 or config['worlds'] != 48 or not config['solo'] or config['players'] != 24
            or config['duration'] != 60 or not config['camera_trace']):
        raise ValueError('expected the matched 384-lobby solo evaluation')
    # Draw the nine six-camera minutes BEFORE looking at a single game score.
    rng = np.random.default_rng(814013)
    full = [(s, int(i)) for j, s in enumerate(seeds)
            for i in rng.choice(config['worlds'], 7 if j < 6 else 6, replace=False)]
    rng.shuffle(full)
    choices = []
    for seed in seeds:
        with np.load(reference/f'{seed}.npz') as raw:
            # Load once per seed. The npz format otherwise decompresses on each access.
            log = {k: raw[k] for k in ('eliminations', 'outcome', 'records', 'positions')}
        for lane in range(config['worlds']):
            if (seed, lane) in full:
                continue
            rec, top = events(log, lane)
            kills, deaths = map(int, rec.sum(0))
            slices = np.lib.stride_tricks.sliding_window_view(rec, LENGTH, axis=0)
            clean = ((slices[:, 1].sum(1) == 0) & (slices[:, 0, :9].sum(1) == 0)
                     & (slices[:, 0, -9:].sum(1) == 0))
            count = slices[:, 0].sum(1)
            starts = np.flatnonzero(clean & (count >= 3))
            if not len(starts):
                continue
            pos = log['positions'][:, lane, :2]
            travel = np.linalg.norm(np.diff(pos, axis=0), axis=1)
            distances = np.convolve(travel, np.ones(LENGTH-1), 'valid')
            i = int(starts[(count[starts]*10000+distances[starts]).argmax()])
            hits = np.flatnonzero(rec[i:i+LENGTH, 0])+i
            choices.append(dict(seed=seed, lane=lane, start=i, end=i+LENGTH, kills=kills, deaths=deaths,
                                best_bot=top, kill_frames=hits.tolist(), distance=int(distances[i]),
                                xy=pos[hits[0]].tolist()))
    chosen = []
    while len(chosen) < 10:
        def priority(c):
            nearby = sum(np.linalg.norm(np.subtract(c['xy'], s['xy'])) < 550 for s in chosen)
            return (len(c['kill_frames']) + min(1., c['distance']/1000) - nearby*1.25
                    + (c['kills'] > c['best_bot'])*1.5)
        best = max(choices, key=priority)
        chosen.append(best)
        choices.remove(best)
    # End on the highest-scoring outright winner where available.
    chosen.append(chosen.pop(max(range(10), key=lambda i: (
        chosen[i]['kills'] > chosen[i]['best_bot'], chosen[i]['kills']))))
    views = full+[(c['seed'], c['lane']) for c in chosen]
    if len(set(views)) != 64:
        raise ValueError('repeated game')
    doc = dict(reference=reference.name, checkpoint=config['checkpoint'], hash=config['checkpoint_hash'],
               full=full, clips=chosen, cameras={s: sorted(l for t, l in views if t == s) for s in seeds})
    folder.mkdir(exist_ok=False, parents=True)
    (folder/'plan.json').write_text(json.dumps(doc, indent=2))
    print(sum(len(c['kill_frames']) for c in chosen), 'highlight kills, cameras', doc['cameras'])


class Capture:
    def __init__(self, folder, reference, seed, lanes):
        self.folder, self.reference, self.seed, self.lanes = folder, reference, seed, lanes
        self.index = torch.tensor(lanes, device='cuda')
        self.pixels = torch.empty((FRAMES, len(lanes), 240, 320, 3), dtype=torch.uint8, pin_memory=True)

    def __call__(self, tick, rgb, controls, event):
        self.pixels[tick].copy_(rgb.index_select(0, self.index), non_blocking=True)

    def save(self, root, meta):
        torch.cuda.synchronize()
        filename = f'{self.seed}.npz'
        with np.load(self.reference/filename) as old, np.load(root/filename) as new:
            for field in ('positions', 'records', 'eliminations', 'camera', 'outcome'):
                np.testing.assert_array_equal(old[field], new[field])
        hashes = {}
        for j, lane in enumerate(self.lanes):
            rgb = np.ascontiguousarray(self.pixels[:, j].numpy())
            np.save(self.folder/f'{self.seed}_{lane}.npy', rgb)
            hashes[lane] = hashlib.sha256(rgb).hexdigest()
        (self.folder/f'{self.seed}.json').write_text(json.dumps(hashes))
        print('Matched full replay', self.seed, self.lanes)


def replay(reference, folder, rank):
    doc = json.loads((folder/'plan.json').read_text())
    config = json.loads((reference/'run.json').read_text())
    expected = config.pop('checkpoint_hash')
    if (doc['reference'] != reference.name or doc['hash'] != expected
            or digest(checkpoint_path(config['checkpoint'])) != expected):
        raise ValueError('plan does not match the benchmark')
    seeds = config.pop('seeds')
    for seed in seeds[rank::4]:
        if (folder/f'{seed}.json').exists():
            continue
        config['name'] = f'{folder.name}_s{seed}'
        attempt = 0
        while (OUT/'persistent'/config['name']).exists():
            attempt += 1
            config['name'] = f'{folder.name}_s{seed}_r{attempt}'
        views = Capture(folder, reference, seed, doc['cameras'][str(seed)])
        simulate(argparse.Namespace(**config, seeds=[seed]), capture=views)
        del views
        torch.cuda.empty_cache()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference')
    p.add_argument('name')
    p.add_argument('--plan', action='store_true')
    p.add_argument('--rank', type=int, choices=range(4))
    a = p.parse_args()
    if not a.reference.isidentifier() or not a.name.isidentifier() or (a.rank is None) != a.plan:
        p.error('supply simple identifiers and either a rank or --plan')
    ref = OUT/'persistent'/a.reference
    dest = OUT/'video'/a.name
    if a.plan:
        plan(ref, dest)
    else:
        with torch.cuda.stream(torch.cuda.Stream()):
            replay(ref, dest, a.rank)
