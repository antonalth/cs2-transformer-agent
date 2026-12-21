"""Matched online BC. Four independent policies share only frozen visual features and targets."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import groupby
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist

from .data import BITS
from .fast import capture
from .index import digest
from .mixed import Video, native_labels, replay_status, view_status
from .motion import Motion
from .plan import pack
from .plan_score import metrics
from .policy import labels
from .pov_display import Display
from .random_views import RandomViews
from .render import Renderer, Replay
from .replay import SCOPED_SCHEMA
from .seven_prepare import MAPS
from .student_data import encoder, split_status
from .student_model import Student

ROOT = Path('/seven')
WORK = Path('/work')
CONTEXTS = (1, 4, 30, 60)
FRAMES = 960


def schedule(rows, seed, per_demo, dev_per_map, smoke):
    """Shuffle demos within map, then spread adjacent map blocks across devices."""
    rng = np.random.default_rng(seed)
    train, dev = [], []
    for name in MAPS:
        pool = [r for r in rows if r['map'] == name and r['split'] != 'test']
        rng.shuffle(pool)
        count = held = 0
        for r in pool:
            if r['split'] == 'train':
                if smoke and count:
                    continue
                choices = rng.permutation(len(r['spans']))
                for i in choices[:per_demo or None]:
                    train.append((r, r['spans'][i]))
                    count += 1
            elif held < dev_per_map:
                minutes = [span for span in r['spans'] if span[2] == FRAMES]
                if minutes:
                    dev.append((r, minutes[rng.integers(len(minutes))]))
                    held += 1
        if not count or held < dev_per_map:
            raise ValueError(f'insufficient {name} data: {count} train, {held} held out')
    return train, dev


def lanes(jobs):
    # Tail padding gets zero loss weight. All real spans occur exactly once.
    jobs = jobs + [(jobs[-1][0], None)] * (-len(jobs) % 4)
    n = len(jobs)//4
    return [jobs[i*n:(i+1)*n] for i in range(4)]


def streaming_order(jobs, inventory):
    """Mix maps in four waves while native data is being prepared in archive order."""
    # The first archive block is almost all Dust II. Spread those matches over
    # the whole run and group others by their position within the remaining maps.
    other = [r for r in inventory if r['map'] != 'de_dust2']
    wave = {r['sha256']: 4*i//len(other) for i, r in enumerate(other)}
    groups = [[] for _ in range(4)]
    for record, span in jobs:
        bucket = wave.get(record['sha'], int(record['sha'][:8], 16) % 4)
        groups[bucket].append((record, span))
    # Align wave boundaries with collectives, with padding only at the very end.
    result = [[] for _ in range(4)]
    tail = []
    for i, group in enumerate(groups):
        block = tail + group
        n = len(block) if i == 3 else len(block)//4*4
        tail = block[n:]
        if not n:
            continue
        for lane, part in zip(result, lanes(block[:n]), strict=True):
            lane.extend(part)
    return [task for lane in result for task in lane if task[1] is not None]


def load_replay(record, wait):
    demo = Replay(Path('/archive/scenes')/record['file'])
    if demo.sha != record['sha'] or demo.map != record['map']:
        raise ValueError('demo identity mismatch')
    folder = ROOT/'native'
    deadline = time.monotonic() + wait
    while not (folder/f'{demo.sha}.npz').exists() and time.monotonic() < deadline:
        time.sleep(2)
    mouse, keys, _, _ = native_labels(folder, demo.sha, demo.tick, demo.ids)
    status = replay_status(folder, demo, viewmodel=True)
    if demo.schema == SCOPED_SCHEMA:
        if os.getenv('M6_REPLAY') != 'scoped-v5':
            raise ValueError('v5 labels need a scoped renderer')
        with np.load(folder/f'{demo.sha}.npz') as z:
            if str(z['scene']) != record['file'] or 'zoom' not in z or 'fov' not in z:
                raise ValueError('incompatible scoped sidecar')
    return demo, mouse, keys, status


def read_job(group, wait, loader=None):
    record = group[0][0]
    demo, mouse, keys, status = (load_replay(record, wait) if loader is None else loader(record))
    samples = []
    for _, span in group:
        if span is None:
            samples.append((demo.map, None))
            continue
        start, slot, length = span
        ix = np.arange(start, start+length)
        if (not demo.valid[ix, slot].all() or not (np.diff(demo.tick[ix]) == 4).all()
                or not (demo.round[ix] == demo.round[start]).all()
                or not (demo.ids[ix] == demo.ids[start]).all()):
            raise ValueError(f'invalid span {demo.sha} {span}')
        state = demo.pack(ix, np.full_like(ix, slot))
        extra = torch.from_numpy(view_status(status, ix, slot))
        raw = torch.from_numpy(mouse[ix, slot])
        buttons = torch.from_numpy(((keys[ix, slot, :, None] >> np.asarray(BITS, np.uint64)) & 1).astype(bool))
        action = torch.cat((raw, pack(labels(raw, buttons))[..., 2:]), -1)
        samples.append((demo.map, (state, extra, action)))
    return samples


def prefetch(jobs, wait):
    groups = iter(list(group) for _, group in groupby(jobs, key=lambda x: x[0]['sha']))
    with ThreadPoolExecutor(2) as pool:
        pending = []
        while True:
            while len(pending) < 3 and (group := next(groups, None)):
                pending.append(pool.submit(read_job, group, wait))
            if not pending:
                return
            yield from pending.pop(0).result()


class SharedVision:
    def __init__(self, path, seed, rank, wait, motion_cls=Motion):
        self.wait = wait
        self.encoder = encoder(path)
        self.motion = motion_cls('cuda', grid=True)
        self.style = RandomViews(seed+rank+1, 'cuda')
        self.pixels = torch.zeros(64, 240, 320, 3, device='cuda', dtype=torch.uint8)
        # Fixed FFT batch avoids caching up to 960 different cuFFT plans.
        # Row zero supplies the preceding frame even across encoder batches.
        self.pair = torch.empty(65, 240, 320, 3, device='cuda', dtype=torch.uint8)
        self.pair.zero_()

        def encode():
            self.pair[1:].copy_(self.pixels)
            return self.encoder(self.pixels).bfloat16(), self.motion.clip(self.pair)[1:]

        for _ in range(4):
            encode()
        self.encode = capture(encode)
        # One clip per rank. Each rank consumes exactly the same two global batches.
        self.local = [torch.empty((FRAMES, *shape), device='cuda', dtype=dtype) for shape, dtype in
                      [((300, 384), torch.bfloat16), ((440,), torch.float32), ((4, 11), torch.float32)]]
        self.shared = [x.new_empty((4*FRAMES, *x.shape[1:])) for x in self.local]
        self.last = torch.arange(FRAMES, device='cuda')
        probe = torch.randint(0, 256, (131, 240, 320, 3), dtype=torch.uint8, device='cuda')
        self.features(probe)
        torch.testing.assert_close(self.local[1][:len(probe)], self.motion.clip(probe), atol=1e-4, rtol=1e-4)

    @torch.no_grad()
    def features(self, pixels):
        n = len(pixels)
        p, f, _ = self.local
        self.pair[0].zero_()
        for i in range(0, n, 64):
            block = pixels[i:i+64]
            self.pixels[:len(block)].copy_(block)
            patches, flow = self.encode()
            p[i:i+len(block)].copy_(patches[:len(block)])
            f[i:i+len(block)].copy_(flow[:len(block)])
            self.pair[0].copy_(block[-1])
        f[0].zero_()

    def stream(self, jobs, train):
        for name, group in groupby(prefetch(jobs, self.wait), key=lambda x: x[0]):
            asset = Path('/assets/de_dust2.cs2map') if name == 'de_dust2' else ROOT/'maps'/name/f'{name}.cs2map'
            # OptiX builds the new acceleration structure outside the Torch allocator.
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            print('map opening', dist.get_rank(), name, 'free GB', torch.cuda.mem_get_info()[0]/1e9)
            with Renderer(WORK/'build/viewmodel/libm6render.so', asset, name, 64, backend='optix') as render:
                display = Display(render, WORK, mesh=True)
                first = True
                for _, sample in group:
                    length = 0
                    if sample is not None:
                        states, status, actions = (v.cuda() for v in sample)
                        length = len(states)
                        style = self.style.sample(1, 64) if train else None
                        chunks = []
                        for s, m in zip(states.split(64), status.split(64), strict=True):
                            hud, items = split_status(m)
                            look = style[:len(s)] if train else None
                            rgb = render(s, sequence=len(s), items=items, style=look)
                            chunks.append(display(rgb, extra=hud, style=look))
                        pixels = torch.cat(chunks)
                        if first:
                            print('render', dist.get_rank(), name, len(pixels), pixels.float().std().item())
                            first = False
                        self.features(pixels)
                        self.local[2][:length].copy_(actions)
                    for x, y in zip(self.local, self.shared, strict=True):
                        x[length:].zero_()
                        dist.all_gather_into_tensor(y, x)
                    sizes = torch.empty(4, dtype=torch.long, device='cuda')
                    dist.all_gather_into_tensor(sizes, torch.tensor([length], device='cuda'))
                    live = (self.last[None] < sizes[:, None]).reshape(-1, 1).expand(-1, 4)
                    yield (*self.shared, live)


def reshape(data, length):
    patches, flow, actions, live = data
    # Keep adjacent-frame motion identical across the attention ablation. It resets
    # at real clip starts in Motion.clip, with no cross-player or cross-round motion.
    return dict(patches=patches.view(-1, length, 300, 384), flow=flow.view(-1, length, 440),
                actions=actions.view(-1, length, 4, 11), live=live.view(-1, length, 4))


def train(net, vision, jobs, args, log, save):
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, fused=True, capturable=True)
    buffers = [torch.empty_like(x[:2*FRAMES]) for x in vision.shared]
    buffers.append(torch.empty(2*FRAMES, 4, dtype=torch.bool, device='cuda'))
    batch = reshape(buffers, net.c.context)

    def update():
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            loss = net.losses(batch)[0]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        return loss.detach()

    steps = 0
    frames = 0
    losses = []
    total = 2*len(jobs)
    start = time.monotonic()
    run = update
    for shared in vision.stream(jobs, train=True):
        for offset in (0, 2*FRAMES):
            for dest, src in zip(buffers, shared, strict=True):
                dest.copy_(src[offset:offset+2*FRAMES])
            if not buffers[-1].any():
                continue
            if steps == 8:
                run = capture(update)
            losses.append(run().clone())
            frames += int(buffers[-1][:, 0].sum())
            steps += 1
            if steps in (1, 10, total) or steps % 50 == 0:
                loss = torch.stack(losses).mean().item()
                if not np.isfinite(loss) or int(opt.state[next(net.parameters())]['step']) != steps:
                    raise RuntimeError(f'invalid update {steps} loss {loss}')
                elapsed = time.monotonic()-start
                log(stage='train', step=steps, total=total, loss=loss, frames=frames, fps=frames/elapsed,
                    elapsed=elapsed, peak_gb=torch.cuda.max_memory_allocated()/1e9)
                losses.clear()
            if steps % 500 == 0 and steps < total:
                save(steps, frames)
    if steps != total:
        raise RuntimeError('missing updates')
    save(steps, frames)
    return frames


@torch.no_grad()
def evaluate(net, vision, jobs, log):
    net.eval()
    length = net.c.context
    def predict(data, size):
        batch = reshape(data, size)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return net(batch['patches'], batch['flow']).reshape(-1, 4, 11)

    results = []
    for i, shared in enumerate(vision.stream(jobs[dist.get_rank()], train=False)):
        for lane in range(4):
            row, span = jobs[lane][i]
            if span is None:
                continue
            data = [x[lane*FRAMES:(lane+1)*FRAMES] for x in shared]
            results.append((row['map'], data[2].clone(), predict(data, length),
                            predict(data, 64) if length > 64 else None))
    for name in (*MAPS, 'all'):
        chosen = [r for r in results if name in (r[0], 'all')]
        target = torch.stack([x[1] for x in chosen])
        for column in ([2, 3] if length > 64 else [2]):
            pred = torch.stack([x[column] for x in chosen])
            log(stage='dev', map=name, clips=len(chosen), reset=length//16 if column == 2 else 4,
                **metrics(pred, target[..., :2], target.long()))
    real = Video(WORK/'paired_dust/dev', WORK/'ticks64')
    pred = []
    for rgb in real.rgb:
        vision.features(torch.tensor(rgb, device='cuda'))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            n = min(length, 64)
            pred.append(net(vision.local[0][:64].view(-1, n, 300, 384),
                            vision.local[1][:64].view(-1, n, 440)).reshape(64, 4, 11))
    raw = torch.tensor(real.mouse, device='cuda')
    target = pack(labels(raw, torch.tensor(real.keys, device='cuda')))
    log(stage='recorded', map='de_dust2', clips=len(pred), **metrics(torch.stack(pred), raw, target))


def run(args, rank):
    torch.manual_seed(args.seed)
    seconds = CONTEXTS[rank]
    index = (ROOT/('preview.json' if args.smoke or args.stream else 'index.json')).read_bytes()
    rows = json.loads(index)
    if args.smoke:
        ready = [{p.stem for p in (ROOT/'native').glob('*.npz')} if rank == 0 else None]
        dist.broadcast_object_list(ready, src=0)
        rows = [r for r in rows if r['sha'] in ready[0]]
    jobs, dev = schedule(rows, args.seed, args.per_demo, args.dev_per_map, args.smoke)
    if args.stream:
        from .seven_prepare import inventory
        jobs = streaming_order(jobs, inventory(Path('/archive')))
    fingerprint = digest(json.dumps([(r['sha'], s) for r, s in jobs+dev]).encode())
    identities = [None]*4
    dist.all_gather_object(identities, fingerprint)
    if len(set(identities)) != 1:
        raise ValueError('inconsistent clip schedule')
    folder = ROOT/'runs'/args.name
    folder.mkdir(parents=True, exist_ok=True)
    name = f'context{seconds}'
    out = folder/f'{name}.jsonl'
    net = Student(1).cuda()
    net.c = replace(net.c, context=16*seconds)
    meta = dict(model=name, variant=1, size='small', backbone='s', viewmodel=True,
                randomized_training=True, demo_window=16*seconds, seed=args.seed, lr=args.lr,
                index=digest(index), schedule=fingerprint, per_demo=args.per_demo,
                dev_per_map=args.dev_per_map, stream=args.stream, parameters=sum(p.numel() for p in net.parameters()))

    def log(**row):
        data = json.dumps(dict(context=seconds, **row), allow_nan=False)
        with out.open('a') as f:
            print(data, file=f)
        print(data, flush=True)

    def save(steps, frames):
        path = folder/f'{name}-step{steps}.pt'
        tmp = path.with_suffix('.partial')
        torch.save(dict(**meta, policy=net.state_dict(), steps=steps, frames=frames), tmp)
        tmp.replace(path)

    out.touch(exist_ok=False)
    expected = sum(s[2] for r, s in jobs)
    log(stage='start', **meta, frames=expected, clips=len(jobs), train_demos=len({r['sha'] for r, s in jobs}),
        maps=Counter(r['map'] for r, s in jobs), full_minutes=sum(s[2] == FRAMES for r, s in jobs))
    vision = SharedVision(args.vision, args.seed, rank, 420 if args.stream else 0)
    frames = train(net, vision, lanes(jobs)[rank], args, log, save)
    if expected != frames:
        raise ValueError('mismatched frame count')
    evaluate(net, vision, lanes(dev), log)
    dist.barrier()
    log(stage='done')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('vision', type=Path)
    parser.add_argument('name')
    parser.add_argument('--seed', type=int, default=61)
    parser.add_argument('--per-demo', type=int, default=2, help='0 uses every span in the training split')
    parser.add_argument('--dev-per-map', type=int, default=12)
    parser.add_argument('--lr', type=float, default=.00025)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--smoke', action='store_true')
    modes.add_argument('--stream', action='store_true', help='use complete split preview while native files arrive')
    args = parser.parse_args()
    if args.per_demo < 0 or args.dev_per_map < 1 or not args.name.isidentifier():
        parser.error('invalid run or sampling settings')
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    torch.cuda.set_per_process_memory_fraction(.62)
    dist.init_process_group('nccl', device_id=torch.device('cuda', rank))
    try:
        if dist.get_world_size() != 4:
            raise ValueError('requires four independent context arms')
        with torch.cuda.stream(torch.cuda.Stream()):
            run(args, rank)
    finally:
        dist.destroy_process_group()
