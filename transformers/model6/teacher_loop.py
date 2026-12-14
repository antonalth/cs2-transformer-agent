"""Privileged state rollouts, control-group substitutions and native demonstrations in cs2.c."""
import argparse
import ctypes as ct
from pathlib import Path
import time

import numpy as np
import torch

from .benchmark import report
from .fast import capture
from .loop import Arena, controls, summary
from .plan import Queue
from .render import Renderer
from .teacher import History, load_teacher


class StateArena(Arena):
    def __init__(self, renderer, libpath, vary=False):
        super().__init__(renderer, libpath)
        self.vary = vary
        ptr, num = ct.c_void_p, ct.c_int
        if vary:
            self.lib.m6_profiles.argtypes = [ptr, num, ct.c_uint32, ptr]
        self.lib.m6_snapshot.argtypes = [ptr, ptr, num, ptr]
        self.lib.m6_reference.argtypes = [ptr, ptr, ptr, ptr, num, num, num, ptr, ptr]
        self.state = self.stats.new_empty(self.n, 108)
        self.idle = self.stats.new_zeros(self.n, 4, 11)
        self.record = self.stats.new_zeros(self.n, 4, 12)

    def reset(self, seed, mode):
        super().reset(seed, mode)
        if self.vary:
            self.check(self.lib.m6_profiles(self.renderer.env.data_ptr(), self.n, seed, self.stream.cuda_stream))

    def observe(self):
        self.check(self.lib.m6_snapshot(self.renderer.env.data_ptr(), self.state.data_ptr(),
                                        self.n, self.stream.cuda_stream))
        return self.state

    def reference(self, action, mask):
        if (action.shape != self.idle.shape or action.dtype != self.idle.dtype or
                action.device != self.idle.device or not action.is_contiguous()):
            raise ValueError("invalid native controls")
        self.check(self.lib.m6_reference(self.renderer.handle, self.renderer.env.data_ptr(), action.data_ptr(),
                                         self.stats.data_ptr(), self.n, 4, mask, self.record.data_ptr(),
                                         self.stream.cuda_stream))
        return self.record

    def check_state(self, seed):
        self.reset(seed, 3)
        initial = self.observe().clone()
        u = self.idle.clone()
        u[..., 0] = 1
        u[..., 1] = -.5
        self.advance(u)
        state = self.observe()
        torch.testing.assert_close(state[:, 3:5], self.stats[:, 10:12])
        delta = (state[:, 3:5]-initial[:, 3:5]+180)%360-180
        torch.testing.assert_close(delta, delta.new_tensor([-4., 2.]).expand_as(delta), atol=.001, rtol=0)
        if not ((state[:, 106] == 4) & (state[:, 107] == 0) & (state[:, 7] > 0)).all():
            raise ValueError("unexpected state packing")
        self.reset(seed, 3)
        torch.testing.assert_close(initial, self.observe())


def collect(env, args):
    """Sample native bot trajectories. Validity is per tick, including the terminal action."""
    states, labels = [], []
    for i in range(args.batches):
        env.reset(args.seed+i, args.mode)
        s, a = [], []
        for _ in range(args.frames):
            s.append(env.observe().clone())
            a.append(env.reference(env.idle, 7).clone())
        states.append(torch.stack(s, 1))
        labels.append(torch.stack(a, 1))
    s, a = torch.cat(states).cpu(), torch.cat(labels).cpu()
    with args.collect.open("xb") as f:
        torch.save(dict(states=s, actions=a, seed=args.seed, batches=args.batches, mode=args.mode,
                        vary=env.vary), f)
    report(stage="collect", seed=args.seed, mode=args.mode, vary=env.vary, episodes=len(s), ticks=int(a[...,11].sum()))


class Actor:
    def __init__(self, model, state, commit, rule):
        self.state, self.model = state, model
        self.history = History(model, len(state))
        self.queue = Queue(len(state), commit, state.device)
        self.rule = rule
        self.reset = torch.ones(len(state), dtype=torch.bool, device=state.device)

    def __call__(self):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = self.history.step(self.state, self.reset)
            if hasattr(self.model, "chunk"):
                self.reset.zero_()
                return self.model.chunk.predict(h)
            fresh = torch.ones_like(self.reset) if self.rule == "restart" else self.reset
            last, prefix = self.queue.inputs(fresh)
            rule = "sample" if self.rule == "cool" else self.rule
            if self.rule == "restart":
                rule = "median"
            plan = self.model.planner.generate(h, last, prefix, rule,
                                               temperature=.8 if self.rule=="cool" else 1.)
            self.reset.zero_()
            return controls(self.queue.advance(plan), True)


def evaluate(env, args, model, name, setting):
    prefix, rule = ("p0","chunk") if setting == "chunk" else setting.split("-")
    commit = int(prefix[1:])
    if rule == "restart" and commit:
        raise ValueError("the restart control uses no committed prefix")
    actor = Actor(model, env.observe(), commit, rule)
    for _ in range(3):
        actor()
    decide = capture(actor)
    for mask in args.reference:
        env.reset(args.seed, args.mode)
        if not mask and args.mode == 0:
            initial = env.observe().clone()
        actor.reset.fill_(True)
        torch.manual_seed(args.seed)
        torch.cuda.synchronize()
        start = time.perf_counter()
        buttons = torch.zeros(env.n, device="cuda")
        for frame in range(args.frames):
            env.observe()
            ticks = env.stats[:,0].clone()
            action = decide()
            if mask:
                expert = env.reference(action, mask)
                if mask & 4:
                    action = expert
            else:
                env.advance(action)
            active = (env.stats[:,0]-ticks)[:,None] > torch.arange(4, device="cuda")
            buttons += (action[...,9]*active).sum(1)
            if (frame+1)%16 == 0 and env.stats[:,5].bool().all().item():
                break
        stats = env.stats.cpu().numpy().astype(float)
        elapsed = time.perf_counter()-start
        if not np.isfinite(stats).all() or not (stats[:,0]>0).all():
            raise ValueError("invalid simulator statistics")
        if not mask and args.mode == 0:
            np.testing.assert_array_equal(initial[:, :2].cpu().numpy(), stats[:,12:14])
        if args.output:
            path = args.output / f"{args.seed}-{name}-{setting}-{args.mode}-{mask}.npy"
            with path.open("xb") as f:
                np.save(f, stats, allow_pickle=False)
        report(stage="teacher_loop", seed=args.seed, mode=args.mode, model=name, setting=setting, vary=env.vary,
               reference=mask, seconds=elapsed, active_button=buttons.sum().item()/stats[:,0].sum(),
               **summary(stats))


@torch.inference_mode()
def run(args):
    build = args.work/"build"
    with Renderer(build/"libm6render.so", args.asset, "de_dust2", args.batch) as renderer:
        env = StateArena(renderer, build/"libm6sim.so", args.vary)
        env.check_state(args.seed)
        if args.collect:
            collect(env, args)
            return
        if args.output:
            args.output.mkdir(parents=True, exist_ok=True)
        for path in args.paths:
            model = load_teacher(path, args.seed)
            for setting in (["chunk"] if hasattr(model, "chunk") else args.settings):
                evaluate(env, args, model, path.stem, setting)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "asset"):
        p.add_argument(key, type=Path)
    p.add_argument("paths", type=Path, nargs="*")
    p.add_argument("--settings", nargs="+", default=["p8-cool","p0-cool","p0-median"])
    p.add_argument("--seed", type=int, default=21450)
    p.add_argument("--mode", type=int, choices=range(5), default=0)
    p.add_argument("--reference", type=int, nargs="+", choices=range(8), default=[0])
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--batches", type=int, default=1)
    p.add_argument("--frames", type=int, default=480)
    p.add_argument("--collect", type=Path)
    p.add_argument("--vary", action="store_true", help="sample upstream bot profiles per episode")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if not (bool(args.paths) ^ bool(args.collect)) or min(args.frames,args.batches) <= 0:
        p.error("provide checkpoints or --collect and positive frame/trajectory counts")
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)
