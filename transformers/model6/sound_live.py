"""Stereo observation for the same five-player CUDA graph as visual evaluation."""

from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import numpy as np
import torch

from .sound_events import Live
from .sound_map import unpack
from .squad69_eval import Camera


class ListeningCamera(Camera):
    """Overlap CPU spatialization of completed transitions with current RGB rendering."""

    def __init__(self, env, net, vision):
        from .team_env import TEAM_BUILD,DM_BUILD
        from .sound_cues import mode
        self.env = env
        self.ticks = None
        if mode() != "legacy":
            if env.ffa and not env.solo:
                raise ValueError("FFA audio requires one policy listener per world")
            self.engine=ct.CDLL(str(DM_BUILD/"libffa_sound.so" if env.ffa else TEAM_BUILD/"libsound_sim.so"))
            if self.engine.m63_bytes()!=env.worlds.size(1):
                raise ValueError("sound kernel ABI")
            self.engine.m7_sound_step.argtypes=[*env.lib.m62_step.argtypes,ct.c_void_p]
            self.device_ticks=torch.zeros(env.count,4,582,device=env.worlds.device)
            self.ticks=torch.empty_like(self.device_ticks,device="cpu",pin_memory=True)
            env.sound_kernel=(self.engine.m7_sound_step,self.device_ticks)
        self.mixers = [Live(env.seats, seed=i) for i in range(env.count)]
        self.pcm = torch.zeros(env.n, 2, 1500, device="cuda")
        self.pinned = torch.empty_like(self.pcm, device="cpu", pin_memory=True)
        self.snapshot = torch.empty_like(env.worlds, device="cpu", pin_memory=True)
        self.pool = ThreadPoolExecutor(1)
        self.distinct = 0
        super().__init__(env, net, vision)

    def bind_worlds(self, env):
        """One evaluation camera alternates between DM and round worlds."""
        if self.env is env or self.ticks is None:
            return
        if (env.ffa or env.worlds.shape != self.env.worlds.shape or env.seats != self.env.seats
                or env.worlds.device != self.env.worlds.device or hasattr(env, 'sound_kernel')):
            raise ValueError('incompatible stereo world switch')
        env.sound_kernel = self.env.sound_kernel
        del self.env.sound_kernel
        self.env = env

    def close(self):
        self.pool.shutdown()
        if self.ticks is not None:
            del self.env.sound_kernel

    def begin(self):
        super().begin()
        for live in self.mixers:
            live.clock = None
        self.distinct = 0

    def _render(self, event):
        event.synchronize()
        poses, meta, effects = unpack(self.snapshot.numpy())
        out = self.pinned.numpy().reshape(len(self.mixers), -1, 2, 1500)
        for i, world in enumerate(self.mixers):
            out[i] = world.step(poses[i], meta[i], effects[i], None if self.ticks is None else self.ticks[i].numpy())
        self.distinct += int(np.any(out))

    def listen(self, worlds):
        self.snapshot.copy_(worlds, non_blocking=True)
        if self.ticks is not None:
            self.ticks.copy_(self.device_ticks,non_blocking=True)
        event = torch.cuda.Event()
        event.record()
        self.pending = self.pool.submit(self._render, event)

    def controls(self):
        self.pending.result()
        self.pcm.copy_(self.pinned, non_blocking=True)
        change = getattr(self,'audio_intervention',None)
        if change=='mute':
            self.pcm.zero_()
        elif change=='ears':
            self.pcm.copy_(self.pcm.flip(1))
        return self.graph()

    def step(self):
        flow = self.motion.live(self.rgb, self.reset)
        p = self.vision(self.rgb).bfloat16()
        x, _ = self.net.features(
            self.rgb[:, None], p[:, None], flow, self.reset[:, None], self.cache, sound=self.pcm[:, None]
        )
        return x[:, 0, :512], x[:, 0, 512:]
