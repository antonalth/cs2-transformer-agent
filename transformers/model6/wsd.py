"""Model6.1 DDP passes, matched four-way tuning, stable train + parallel cooldowns."""
import argparse
import copy
from dataclasses import dataclass
import gc
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist

from .index import digest
from .wsd_data import HOUR, WORLD, ROOT, Vision, schedule, identity, batches
from .wsd_step import Trainer, denominators
from .wsd_motion import FusedMotion

TRIALS = ((1.5e-4, .01), (3e-4, .01), (3e-4, .05), (6e-4, .05))
TARGETS = (250, 500, 1000, 2500)


@dataclass(frozen=True)
class Decay:
    label: str
    fork: int
    end: int

    def rate(self, peak, step):
        # The trunk's peak is restored by continuing its independent optimizer.
        t = (step-self.fork)/(self.end-self.fork)
        return peak * (1.-.99*t)


def milestones(frames, full):
    def at(value):
        return min(len(frames), int(np.searchsorted(frames, value))+1)
    values = [(f'{h}h', h*HOUR) for h in TARGETS] if full else []
    values.append(('final', int(frames[-1])))
    result = []
    for label, n in values:
        end = at(n)
        fork = min(at(n*.9), end-1)
        if result and fork <= result[-1].end:
            raise ValueError('overlapping cooldowns')
        result.append(Decay(label, fork, end))
    return result


def atomic_save(path, state):
    tmp = path.with_suffix('.partial')
    torch.save(state, tmp)
    tmp.replace(path)


def inherit(spec, parent, state):
    """Keep local batch offsets separate from AdamW's cumulative step counter."""
    previous = state['spec']
    if state['branch'] is not None or state['steps'] != previous['steps']:
        raise ValueError('a new pass requires a completed stable checkpoint')
    keys = ('index', 'mode', 'peak', 'wd', 'warmup', 'world', 'betas', 'schema', 'fused_motion')
    if (spec['mode'] == 'sweep' or any(spec.get(k) != previous.get(k) for k in keys)
            or spec['mode'] == 'full' and previous['frames'] != spec['frames']):
        raise ValueError('incompatible training pass')
    if spec['seed'] == previous['seed'] or spec['schedule'] == previous['schedule']:
        raise ValueError('use a new shuffle and appearance seed for each pass')
    spec.update(parent=parent, prior_steps=previous.get('prior_steps', 0)+state['steps'],
                prior_frames=previous.get('prior_frames', 0)+previous['frames'],
                dev_seed=previous.get('dev_seed', previous['seed']))


def deadline_reached(until, rank):
    # All four ranks must make the same decision even at a clock boundary.
    stop = torch.tensor([rank == 0 and time.time() >= until], device='cuda', dtype=torch.int32)
    dist.broadcast(stop, src=0)
    return bool(stop.item())


def rng(vision):
    return dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(),
                style=vision.style.rng.get_state())


def restore_rng(state, vision):
    torch.set_rng_state(state['cpu'])
    torch.cuda.set_rng_state(state['cuda'])
    vision.style.rng.set_state(state['style'])


class Run:
    def __init__(self, args):
        self.args = args
        self.rank = dist.get_rank()
        self.sweep = args.mode == 'sweep'
        self.writer = self.sweep or self.rank == 0
        self.root = ROOT/'runs'/args.name
        if self.sweep:
            self.root = self.root/f'trial{self.rank}'
            self.peak, self.wd = TRIALS[self.rank]
        else:
            self.peak, self.wd = args.lr, args.wd
        self.root.mkdir(parents=True, exist_ok=True)
        self.logpath = self.root/'metrics.jsonl'
        if self.writer and not args.resume:
            self.logpath.touch(exist_ok=False)
        index = (ROOT/'index.json').read_bytes()
        self.lanes, self.frames = schedule(json.loads(index), args.seed, args.hours)
        stamp = identity(self.lanes)
        hashes = [None]*WORLD
        dist.all_gather_object(hashes, stamp)
        if len(set(hashes)) != 1:
            raise ValueError('data order differs across ranks')
        self.decays = milestones(self.frames, args.mode == 'full')
        self.spec = dict(seed=args.seed, index=digest(index), schedule=stamp, mode=args.mode,
                         peak=self.peak, wd=self.wd, warmup=args.warmup, steps=len(self.frames),
                         frames=int(self.frames[-1]), world=WORLD, betas=[.9, .95],
                         cooldowns=[vars(d) for d in self.decays], schema=1)
        if args.fused_motion:
            self.spec['fused_motion'] = True
        torch.manual_seed(args.seed)
        self.trunk = self.new()
        self.branch = None
        if args.next_pass_from:
            path = ROOT/'runs'/args.next_pass_from/'latest.pt'
            state = torch.load(path, map_location='cpu', weights_only=True)
            inherit(self.spec, args.next_pass_from, state)
            if not args.resume:
                # The new schedule and style generator start at zero. AdamW does not.
                self.trunk.restore(state['trunk'])
                self.trunk.verify(self.spec['prior_steps'])
            del state
        self.prior_steps = self.spec.get('prior_steps', 0)
        options = dict(motion_cls=FusedMotion) if args.fused_motion else {}
        self.vision = Vision(args.vision, args.seed, self.rank, 0, **options)
        if args.dev_per_map:
            from .wsd_eval import cache_dev
            self.dev = cache_dev(self)
        self.offset = 0
        if args.resume:
            self.load(args.resume)
        self.log(stage='resume' if args.resume else 'start', **self.spec, offset=self.offset,
                 ddp=not self.sweep, graphs=not args.eager, context=60, until=args.until,
                 clips=sum(len(p.samples) for lane in self.lanes for p in lane),
                 demos=len({r['sha'] for lane in self.lanes for p in lane for r, _ in p.samples}))

    def log(self, **row):
        if self.writer:
            line = json.dumps(row, allow_nan=False)
            with self.logpath.open('a') as f:
                print(line, file=f)
            print(self.rank, line, flush=True)

    def new(self):
        return Trainer(self.rank, self.wd, self.sweep, graph=not self.args.eager)

    def save(self, step, name):
        states = [rng(self.vision)]
        if not self.sweep:
            states = [None]*WORLD
            dist.all_gather_object(states, rng(self.vision))
        if self.writer:
            atomic_save(self.root/f'{name}.pt', dict(spec=self.spec, steps=step, rng=states,
                        trunk=self.trunk.state(), branch=self.branch.state() if self.branch else None))
        dist.barrier()

    def load(self, name):
        state = torch.load(self.root/f'{name}.pt', map_location='cpu', weights_only=True)
        if state['spec'] != self.spec:
            raise ValueError('resume configuration or dataset mismatch')
        self.offset = state['steps']
        self.trunk.restore(state['trunk'])
        if state['branch']:
            self.branch = self.new()
            self.branch.restore(state['branch'])
        restore_rng(state['rng'][0 if self.sweep else self.rank], self.vision)
        self.trunk.verify(self.prior_steps+self.offset)
        if self.branch:
            self.branch.verify(self.prior_steps+self.offset)

    def snapshot(self, trainer, label, step, variant):
        if self.writer:
            atomic_save(self.root/f'{label}-{variant}.pt', dict(
                model=label, variant=1, size='small', demo_window=960, backbone='s', viewmodel=True,
                spec=self.spec, steps=step, frames=int(self.frames[step-1]), policy=trainer.net.state_dict()))

    def finish_branch(self, decay):
        n = decay.end
        delta = self.branch.verify(self.prior_steps+n)
        self.trunk.verify(self.prior_steps+n)
        self.snapshot(self.trunk, decay.label, n, 'stable')
        self.snapshot(self.branch, decay.label, n, 'cooled')
        self.log(stage='cooldown', step=n, label=decay.label, end_lr=decay.rate(self.peak,n),
                 frames=int(self.frames[n-1]), replica_max_diff=delta)
        if self.args.mode != 'bench' or self.args.dev_per_map:
            from .wsd_eval import evaluate
            evaluate(self, decay.label)
        self.branch = None
        self.save(n, 'latest')

    def report(self, stats, step, begin, then, lr, branch_lr):
        stats = torch.stack(stats).mean(0)
        if not self.sweep:
            dist.all_reduce(stats)
            stats[1:] /= WORLD
        elapsed = time.monotonic()-then
        if not torch.isfinite(stats).all():
            raise ValueError('nonfinite training statistics')
        valid = int(self.frames[step-1])
        prev = int(self.frames[begin-1]) if begin else 0
        self.log(stage='train', step=step, frames=valid, hours=valid/HOUR, lr=lr, branch_lr=branch_lr,
                 optimizer_step=self.prior_steps+step,
                 total_hours=(self.spec.get('prior_frames', 0)+valid)/HOUR,
                 loss=stats[0].item(), grad=stats[1].item(), fps=(valid-prev)/elapsed,
                 seconds=elapsed, peak_gb=torch.cuda.max_memory_allocated()/1e9)

    def profile(self, step):
        events = self.vision.timing
        self.vision.timing = None
        events[-1].synchronize()
        names = ('render', 'vision', 'counts_and_wait', 'ddp_update')
        # Map loading and host-side reader stalls before the first event are
        # reflected in wall throughput only. Report the mean across all ranks.
        spans = [[events[i+j].elapsed_time(events[i+j+1]) for j in range(4)]
                 for i in range(0, len(events), 5)]
        durations = torch.tensor(spans, device='cuda').mean(0)
        dist.all_reduce(durations)
        self.log(stage='profile', step=step, samples=len(spans)*WORLD,
                 mean_ms=dict(zip(names, (durations/WORLD).tolist())))

    def train(self):
        args = self.args
        begin = self.offset
        stats = []
        start = then = time.monotonic()
        dist.barrier()
        for step, parts in enumerate(batches(self.vision, self.lanes, self.rank, begin, self.sweep), begin+1):
            decay = next(d for d in self.decays if d.end >= step)
            if step == decay.fork+1:
                self.branch = self.new()
                self.branch.restore(copy.deepcopy(self.trunk.state()))
                self.log(stage='fork', step=step-1, label=decay.label, end=decay.end)
            counts = denominators(parts, not self.sweep)
            self.vision.mark()
            rate = self.peak*min(1., (self.prior_steps+step)/args.warmup)
            stats.append(self.trunk.update(parts, counts, rate))
            self.vision.mark()
            if not self.sweep and step == self.offset+13:
                delta = self.trunk.verify(self.prior_steps+step)
                self.log(stage='sync', step=step, replica_max_diff=delta,
                         captured=self.trunk.replay is not None)
                self.vision.timing = []
            if not self.sweep and step == self.offset+50:
                self.profile(step)
            branch_lr = None
            if self.branch:
                branch_lr = decay.rate(self.peak, step)
                cooled = self.branch.update(parts, counts, branch_lr)
                if step % 100 == 0 or step == decay.end:
                    if not torch.isfinite(cooled).all():
                        raise ValueError('nonfinite cooldown')
            timed_out = (args.until is not None and step < len(self.frames)
                         and (step % 10 == 0 or step == self.offset+1)
                         and deadline_reached(args.until, self.rank))
            if (timed_out or step % args.log_every == 0 or step in (1, 13, decay.fork, decay.end, args.stop)
                    or step == self.offset+1):
                self.report(stats, step, begin, then, rate, branch_lr)
                stats.clear()
                begin, then = step, time.monotonic()
            if step == decay.fork:
                # The next iterator advance samples a new appearance. Save before that.
                self.save(step, decay.label+'-fork')
            if step == decay.end:
                self.finish_branch(decay)
                then = time.monotonic()
            elif timed_out or step % args.save_every == 0 or step == args.stop:
                delta = self.trunk.verify(self.prior_steps+step)
                self.save(step, 'latest')
                self.log(stage='saved', step=step, replica_max_diff=delta)
            if timed_out:
                self.snapshot(self.trunk, 'deadline', step, 'stable')
                dist.barrier()
                self.log(stage='deadline', step=step, optimizer_step=self.prior_steps+step,
                         frames=int(self.frames[step-1]))
                return
            if step == args.stop:
                return
        dist.barrier()
        self.log(stage='done', seconds=time.monotonic()-start, steps=len(self.frames))

    def benchmark(self):
        # Repeat an identical real batch with zero LR. Discard these optimizer states.
        parts = next(batches(self.vision, self.lanes, self.rank, 0, False))
        counts = denominators(parts, True)
        for _ in range(12):
            self.trunk.update(parts, counts, 0.)
        for graph in (False, True):
            self.trunk.graph = graph
            self.trunk.calls = 12
            self.trunk.update(parts, counts, 0.)
            dist.barrier()
            torch.cuda.synchronize()
            then = time.monotonic()
            for _ in range(30):
                stats = self.trunk.update(parts, counts, 0.)
            torch.cuda.synchronize()
            elapsed = time.monotonic()-then
            self.log(stage='step_bench', graph=graph, ms=elapsed*1000/30, loss=float(stats[0]),
                     valid_fps=30*int(self.frames[0])/elapsed)
        self.trunk.verify(74)
        del self.trunk
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.manual_seed(self.args.seed)
        self.trunk = self.new()
        self.vision.style.rng.manual_seed(self.args.seed+self.rank+1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('vision', type=Path)
    parser.add_argument('mode', choices=['bench', 'sweep', 'full'])
    parser.add_argument('name')
    parser.add_argument('--lr', type=float, default=.0003)
    parser.add_argument('--wd', type=float, default=.05)
    parser.add_argument('--seed', type=int, default=61)
    parser.add_argument('--hours', type=float)
    parser.add_argument('--dev-per-map', type=int, default=0)
    parser.add_argument('--warmup', type=int, default=1500)
    parser.add_argument('--save-every', type=int, default=1000)
    parser.add_argument('--log-every', type=int, default=100)
    parser.add_argument('--resume')
    parser.add_argument('--next-pass-from', help='completed run with a stable latest.pt')
    parser.add_argument('--until', type=int, help='Unix time to save and end this pass early')
    parser.add_argument('--stop', type=int)
    parser.add_argument('--eager', action='store_true')
    parser.add_argument('--fused-motion', action='store_true')
    args = parser.parse_args()
    if args.next_pass_from and (not args.next_pass_from.isidentifier() or
                                args.next_pass_from == args.name or args.mode == 'sweep'):
        parser.error('specify a separate completed DDP run')
    if args.until is not None and args.mode == 'sweep':
        parser.error('deadline is for DDP runs only')
    if args.dev_per_map and (args.mode == 'sweep' or args.dev_per_map < WORLD):
        parser.error('rendered evaluation requires DDP and at least four dev clips per map')
    if args.mode == 'full' and args.hours is not None:
        parser.error('full mode consumes the entire verified split')
    if args.mode == 'sweep' and args.hours is None:
        args.hours = 100
    if args.mode == 'bench' and args.hours is None:
        args.hours = 2
    if (not args.name.isidentifier() or args.resume and Path(args.resume).name != args.resume
            or min(args.log_every, args.save_every, args.warmup) < 1 or args.wd < 0 or args.lr <= 0):
        parser.error('invalid run settings')
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    torch.cuda.set_per_process_memory_fraction(.62)
    dist.init_process_group('nccl', device_id=torch.device('cuda', rank))
    run = None
    try:
        if dist.get_world_size() != WORLD:
            raise ValueError('requires four local GPUs')
        with torch.cuda.stream(torch.cuda.Stream()):
            run = Run(args)
            if args.mode == 'bench' and not args.resume and not args.next_pass_from and not args.eager:
                run.benchmark()
            run.train()
    finally:
        # Captured NCCL nodes retain communicator references until graph destruction.
        if run is not None:
            run.trunk.replay = None
            if run.branch is not None:
                run.branch.replay = None
        del run
        gc.collect()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
