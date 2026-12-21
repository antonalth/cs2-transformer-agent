"""Reproducible, length-bucketed single-epoch schedules. Each lane renders its own POVs."""
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import groupby
import hashlib
from pathlib import Path
import random

import numpy as np
import torch
import torch.distributed as dist

from .seven import (FRAMES, MAPS, ROOT, WORK, Display, Renderer, SharedVision,
                    load_replay, read_job, split_status)

HZ = 16
HOUR = HZ * 3600
WORLD = 4
MAX_CLIPS = 16


@dataclass(slots=True)
class Pack:
    name: str
    samples: list
    frames: int

def schedule(rows, seed, hours=None):
    """Shuffle nearby demos together, limiting renderer switches and host memory.

    Bounded runs draw equal numbers of frames in proportion to each map's
    coverage. No clips repeat. With hours=None every valid frame is visited.
    """
    rng = random.Random(seed)
    ready = {}
    total = sum(r['frames'] for r in rows if r['split'] == 'train')
    waves = 32 if hours is None else (2 if hours >= 50 else 1)
    for name in MAPS:
        demos = [r for r in rows if r['split'] == 'train' and r['map'] == name]
        rng.shuffle(demos)
        target = None if hours is None else round(hours*HOUR*sum(r['frames'] for r in demos)/total)
        used, chosen = 0, []
        for demo in demos:
            spans = demo['spans'][:]
            rng.shuffle(spans)
            if target is not None:
                # A spread across matches, also for the short sweep.
                spans = spans[:max(4, int(len(spans)*hours*HOUR/total*1.12)+1)]
            selected = []
            for span in spans:
                selected.append((demo, span))
                used += span[2]
                if target is not None and used >= target:
                    break
            chosen.append(selected)
            if target is not None and used >= target:
                break
        if not chosen or (target is not None and used < target):
            raise ValueError(f'insufficient {name} samples for {hours} hours')
        ready[name] = chosen
    lanes = [[] for _ in range(WORLD)]
    for wave in range(waves):
        group = []
        for name, demos in ready.items():
            first, last = len(demos)*wave//waves, len(demos)*(wave+1)//waves
            for i in range(first, last, 8):
                entries = [pair for samples in demos[i:min(i+8, last)] for pair in samples]
                rng.shuffle(entries)
                block, short, used = [], [], 0
                for entry in entries:
                    n = entry[1][2]
                    if n > 480:
                        block.append(Pack(name, [entry], n))
                    else:
                        short.append(entry)
                        used += n
                        if used >= 360 or len(short) == MAX_CLIPS:
                            block.append(Pack(name, short, used))
                            short, used = [], 0
                if short:
                    block.append(Pack(name, short, used))
                rng.shuffle(block)
                group.extend(block)
        if not group:
            continue
        while len(group) % WORLD:
            group.append(Pack(group[-1].name, [], 0))
        n = len(group)//WORLD
        for rank, lane in enumerate(lanes):
            lane.extend(group[rank*n:(rank+1)*n])
    counts = np.asarray([[p.frames for p in lane] for lane in lanes], dtype=np.int64).sum(0)
    if not len(counts) or counts.min() < 1 or (hours is None and int(counts.sum()) != total):
        raise ValueError('incomplete data schedule')
    return lanes, np.cumsum(counts)


def identity(lanes):
    h = hashlib.sha256()
    for lane in lanes:
        for p in lane:
            h.update(f'{p.name}/{p.frames}/'.encode())
            for demo, span in p.samples:
                h.update(f"{demo['sha']}:{span}".encode())
    return h.hexdigest()


def prefetch(lane):
    # A single reader owns this cache, so there is no shared mutable NumPy state.
    cache = OrderedDict()

    def load(record):
        key = record['sha']
        if key not in cache:
            cache[key] = load_replay(record, 0)
            if len(cache) > 10:
                cache.popitem(last=False)
        cache.move_to_end(key)
        return cache[key]

    def read(pack):
        samples = [read_job([entry], 0, loader=load)[0][1] for entry in pack.samples]
        if not samples:
            return pack, None
        return pack, tuple(torch.cat(values).pin_memory() for values in zip(*samples))

    it = iter(lane)
    with ThreadPoolExecutor(1) as pool:
        pending = deque()
        while True:
            while len(pending) < 6 and (pack := next(it, None)) is not None:
                pending.append(pool.submit(read, pack))
            if not pending:
                return
            yield pending.popleft().result()


class Vision(SharedVision):
    """Motion and causal rendering reset at each POV, regardless of packing."""

    timing = None

    def mark(self):
        if self.timing is not None:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            self.timing.append(event)

    @torch.no_grad()
    def stream_local(self, lane):
        for name, group in groupby(prefetch(lane), key=lambda x: x[0].name):
            asset = Path('/assets/de_dust2.cs2map') if name == 'de_dust2' else ROOT/'maps'/name/f'{name}.cs2map'
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            with Renderer(WORK/'build/viewmodel/libm6render.so', asset, name, 64, backend='optix') as render:
                display = Display(render, WORK, mesh=True)
                for pack, data in group:
                    self.mark()
                    if data is not None:
                        states, status, actions = (v.cuda(non_blocking=True) for v in data)
                        lengths = [s[2] for _, s in pack.samples]
                        styles = self.style.sample(len(lengths), 64).unflatten(0, (-1, 64))
                        chunks = []
                        for s, m, style in zip(states.split(lengths), status.split(lengths), styles, strict=True):
                            for frames, meta in zip(s.split(64), m.split(64), strict=True):
                                hud, items = split_status(meta)
                                look = style[:len(frames)]
                                rgb = render(frames, sequence=len(frames), items=items, style=look)
                                chunks.append(display(rgb, extra=hud, style=look))
                        pixels = torch.cat(chunks)
                        self.mark()
                        self.features(pixels)
                        self.local[2][:pack.frames].copy_(actions)
                        del pixels, chunks
                    else:
                        self.mark()
                    for buf in self.local:
                        buf[pack.frames:].zero_()
                    self.mark()
                    yield self.local


def layout(pack):
    # Last segment absorbs any masked padding. Empty segments keep the graph static.
    lengths = [s[2] for _, s in pack.samples]
    ends = np.cumsum([0, *lengths]).tolist()
    ends += [FRAMES]*(MAX_CLIPS+2-len(ends))
    return ends


def batches(vision, lanes, rank, start, sweep):
    for step, local in enumerate(vision.stream_local(lanes[rank][start:]), start):
        if sweep:
            # Only independent hyperparameter trials share features across devices.
            for src, dst in zip(local, vision.shared, strict=True):
                dist.all_gather_into_tensor(dst, src)
            yield [(tuple(v[i*FRAMES:(i+1)*FRAMES] for v in vision.shared), lanes[i][step])
                   for i in range(WORLD)]
        else:
            yield [(local, lanes[rank][step])]
