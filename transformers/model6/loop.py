"""Paired closed-loop pixel rollouts in independent GPU-resident cs2.c environments."""
import argparse
import ctypes as ct
from pathlib import Path
import time

import numpy as np
import torch

from .benchmark import report
from .fast import Stream
from .plan import PlanPolicy, Queue, pack
from .policy import Policy, Config, degrees, greedy
from .render import Renderer


def controls(actions, native):
    # The old policy predicts two cumulative 32 Hz deltas per observation.
    angles = degrees(actions[..., :2])
    if not native:
        angles = angles * .5
    output = torch.cat((angles, actions[..., 2:].float()), -1)
    return output.contiguous() if native else output.repeat_interleave(2, 1)


class Actor(Stream):
    def __init__(self, model, vision, batch, commit, rule, stride=4, shared=None):
        super().__init__(model, vision, batch, sample=False)
        self.present.zero_()
        self.temperature = .8 if rule == "cool" else 1.
        self.rule = "sample" if rule == "cool" else rule
        self.queue = Queue(batch, commit, self.rgb.device, stride) if isinstance(model, PlanPolicy) else None
        self.second_phase = shared is not None
        if self.second_phase:
            self.queue = shared

    @torch.inference_mode()
    def eager(self):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            fresh = self.reset | (self.cache[1] == 0)
            cue = self.motion.live(self.rgb, fresh) if self.motion else None
            h = self.model.observe(self.vision(self.rgb)[:, None], self.audio, self.present,
                                   cache=self.cache, reset=self.reset, motion=cue)
            if self.queue is not None:
                # First phase has already handled the episode reset on the shared queue.
                last, prefix = self.queue.inputs(self.reset if self.second_phase else fresh)
                plan = self.model.planner.generate(h[:, 0], last, prefix, self.rule, temperature=self.temperature)
                return controls(self.queue.advance(plan), True)
            if self.rule == "sample":
                acts, _ = self.model.actions(h, sample=True)
            else:
                acts = greedy(self.model.actions(h, decoder=self.rule), self.rule)
            return controls(pack(acts)[:, 0], False)


class Arena:
    def __init__(self, renderer, libpath):
        self.renderer = renderer
        self.stream = renderer.stream
        self.n = len(renderer.env)
        self.display = None
        self.stats = torch.zeros(self.n, 16, device=renderer.device)
        self.rgb = torch.empty(self.n, 240, 320, 3, device=renderer.device, dtype=torch.uint8)
        lib = self.lib = ct.CDLL(str(libpath))
        ptr, num = ct.c_void_p, ct.c_int
        lib.cs2_sim_reset_gpu.argtypes = [ptr,num,ptr,ct.c_uint32,ct.c_uint8,ptr]
        lib.m6_view.argtypes = [ptr,ptr,ptr,num,ptr]
        lib.m6_advance.argtypes = [ptr,ptr,ptr,ptr,num,num,ptr]

    def check(self, rc):
        if rc:
            raise RuntimeError(f"simulator CUDA error {rc}")

    def reset(self, seed, mode):
        self.stats.zero_()
        self.check(self.lib.cs2_sim_reset_gpu(self.renderer.env.data_ptr(), self.n, self.renderer.handle,
                                              seed, mode, self.stream.cuda_stream))

    def view(self):
        self.check(self.lib.m6_view(self.renderer.handle, self.renderer.env.data_ptr(), self.rgb.data_ptr(),
                                    self.n, self.stream.cuda_stream))
        if self.display is not None:
            self.rgb.copy_(self.display(self.rgb, live=True))
        return self.rgb

    def advance(self, action):
        if (action.shape not in ((self.n,4,11), (self.n,2,11)) or action.dtype != torch.float32 or not action.is_contiguous()
                or action.device != self.stats.device or torch.cuda.current_stream() != self.stream):
            raise ValueError("expected contiguous native float controls on the arena device and stream")
        self.check(self.lib.m6_advance(self.renderer.handle, self.renderer.env.data_ptr(), action.data_ptr(),
                                       self.stats.data_ptr(), self.n, action.size(1), self.stream.cuda_stream))

    def verify(self, seed):
        # Exercise the actual feedback path with a known camera command in free roam.
        u = torch.zeros(self.n, 4, 11, device=self.stats.device)
        self.reset(seed, 3)
        initial = self.view().clone()
        self.advance(u)
        idle, start = self.view().clone(), self.stats.clone()
        self.reset(seed, 3)
        torch.testing.assert_close(self.view(), initial)
        u[:, :, :2] = 1.
        self.advance(u)
        change = (self.stats[:, 10:12]-start[:, 10:12]+180)%360-180
        torch.testing.assert_close(change, torch.full_like(change, -4.), atol=.001, rtol=0)
        changed = (idle != self.view()).flatten(1).any(1)
        if not changed.all() or not (self.stats[:, 0] == 4).all():
            raise RuntimeError("camera controls did not change rendered observations")


def load(path):
    data = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    run = data["run"]
    cls = PlanPolicy if run.get("plan_ticks") == 16 else Policy
    model = cls(Config(**run["config"]))
    model.load_state_dict(data["policy"])
    return model.cuda().eval()


def summary(stats):
    ticks = stats[:,0].sum()
    return dict(ticks=ticks, episodes=len(stats), done=stats[:,5].sum(), wins=stats[:,6].sum(),
                losses=stats[:,7].sum(), reward=stats[:,4].mean(), travel=stats[:,1].mean(),
                displacement=np.linalg.norm(stats[:,8:10]-stats[:,12:14], axis=1).mean(),
                turn_per_second=64*stats[:,2].sum()/ticks, stationary=stats[:,3].sum()/ticks,
                moving_key=stats[:,14].sum()/ticks, pitch_limit=stats[:,15].sum()/ticks)


@torch.inference_mode()
def run(args):
    from transformers import AutoModel
    from .vision import FrozenSmall
    vision = FrozenSmall(AutoModel.from_pretrained(args.vision, local_files_only=True).cuda().eval())
    net = {"base": load(args.baseline), "plan": load(args.planner)}
    build = args.work / "build"
    rank = args.rank
    torch.manual_seed(2026+rank)
    seed = args.seed+rank
    with Renderer(build/"libm6render.so", args.asset, "de_dust2", args.batch, backend="optix") as renderer:
        env = Arena(renderer, build/"libm6sim.so")
        env.verify(seed)
        report(stage="feedback", rank=rank, checked=env.n)
        for setting in args.settings:
            name, rule = setting.split("-")
            commit = 0 if name == "base" else int(name[1:])
            model = net["base" if name == "base" else "plan"]
            actors = [Actor(model, vision, env.n, commit, rule, args.stride)]
            if args.stride == 2:
                # Two interleaved histories retain the trained 16 Hz visual interval.
                actors.append(Actor(model, vision, env.n, commit, rule, 2, actors[0].queue))
            requests = [actor.compile() for actor in actors]
            for mode in args.modes:
                # Replay graphs operate on fixed tensors. Discard warmup and start each
                # policy from identical environment seeds and empty histories.
                env.reset(seed, mode)
                for i in range(6):
                    phase = i % len(actors)
                    actors[phase].rgb.copy_(env.view())
                    env.advance(requests[phase]())
                torch.cuda.synchronize()
                torch.manual_seed(seed)
                env.reset(seed, mode)
                for actor in actors:
                    actor.cache[1].zero_()
                frames = (args.frames if mode != 0 else args.duel_frames)*len(actors)
                timings = [[torch.cuda.Event(enable_timing=True) for _ in range(4)] for _ in range(frames)]
                torch.cuda.synchronize()
                start = time.perf_counter()
                for i, (a,b,c,d) in enumerate(timings):
                    phase = i % len(actors)
                    a.record()
                    actors[phase].rgb.copy_(env.view())
                    b.record()
                    action = requests[phase]()
                    c.record()
                    env.advance(action)
                    d.record()
                    if mode == 0 and (i+1) % 64 == 0 and env.stats[:,5].bool().all().item():
                        frames = i+1
                        timings = timings[:frames]
                        break
                torch.cuda.synchronize()
                seconds = time.perf_counter()-start
                stats = env.stats.cpu().numpy().astype(float)
                if not np.isfinite(stats).all() or not (stats[:,0] > 0).all():
                    raise RuntimeError("invalid rollout")
                ms = np.array([[a.elapsed_time(b), b.elapsed_time(c), c.elapsed_time(d), a.elapsed_time(d)]
                               for a,b,c,d in timings])
                if args.output:
                    np.save(args.output / f"{rank}-{setting}-{mode}.npy", stats)
                report(stage="loop", rank=rank, seed=seed, mode=mode, setting=setting, frames=frames,
                       stride=args.stride, seconds=seconds, fps=frames*env.n/seconds,
                       active_fps=stats[:,0].sum()/args.stride/seconds,
                       p50=np.median(ms, axis=0).tolist(), p99=np.percentile(ms,99,axis=0).tolist(),
                       **summary(stats))
            del actors, requests, actor


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "vision", "asset", "baseline", "planner"):
        p.add_argument(key, type=Path)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--seed", type=int, default=6210)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--stride", type=int, choices=(2,4), default=4)
    p.add_argument("--frames", type=int, default=160)
    p.add_argument("--duel-frames", type=int, default=480)
    p.add_argument("--modes", type=int, choices=range(5), nargs="+", default=[3,0])
    p.add_argument("--settings", nargs="+", default=["base-median","base-sample","p0-sample","p8-sample","p8-median"])
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.stride == 2 and any(s.startswith("base") for s in args.settings):
        p.error("the baseline requires four ticks per observation")
    if "base-cool" in args.settings:
        p.error("temperature experiment requires the planner")
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)
