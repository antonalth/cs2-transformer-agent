"""Persistent Dust II worlds. An action batch is flattened world-major, then by teammate."""
import ctypes as ct
import json

import numpy as np
import torch

from .rl_pilot import StateArena, BUILD, WORK, Display, OUT

KINDS = ('short', 'demo', 'small', 'team', 'full')
REASONS = ('open', 'elimination', 'objective', 'reversal', 'clock', 'unused', 'watchdog')


def load_scenes():
    with np.load(OUT / 'rounds.npz', allow_pickle=False) as z:
        info = json.loads(str(z['info']))
        scenes, status, remaining, gear = (z[k] for k in ('scene', 'status', 'remaining', 'gear'))
        sources = set(z['sources'])
    if not {r['sha'] for r in info} <= sources:
        raise ValueError('unknown scene provenance')
    with np.load(OUT / 'prefix.npz') as z:
        held = {r['series'] for r in json.loads(str(z['info']))}
    if any(r['series'] in held for r in info):
        raise ValueError('training/development overlap')
    n = len(scenes)
    packed = np.concatenate((scenes[:, -2:].reshape(n, 216), status.reshape(n, 110),
                             remaining[:, None]), axis=1, dtype=np.float32)
    players = scenes[:, -1, :90].reshape(n, 10, 9)
    live = players[..., 7] > 0
    teams = players[..., 6]
    slots = scenes[:, -1, 107].astype(int)
    # Check every index that can affect writes in the CUDA restore path.
    if (not np.isfinite(packed).all() or n == 0 or (slots < 0).any() or (slots >= 10).any()
            or not live[np.arange(n), slots].all() or not np.isin(teams[live], (2, 3)).all()
            or not ((remaining >= 640) & (remaining <= 1920)).all()
            or gear.ndim != 3 or gear.shape[0] != 2 or gear.shape[2] != 3 or not gear.shape[1]):
        raise ValueError('invalid round bank')
    for team in (2, 3):
        count = (live & (teams == team)).sum(1)
        if ((count < 1) | (count > 5)).any():
            raise ValueError('invalid team size')
    for item in (status[..., 6][live], gear[..., 2]):
        if not ((item > 0) & (item <= 36) & (item != 7) & (item != 17)).all():
            raise ValueError('invalid active item')
    return (torch.tensor(packed, device='cuda').contiguous(),
            torch.tensor(gear, dtype=torch.int32, device='cuda').contiguous())


class Worlds(StateArena):
    def __init__(self, renderer, bank, seats=1):
        super().__init__(renderer, BUILD / 'librounds.so')
        if not 1 <= seats <= 5 or self.n % seats:
            raise ValueError('one to five teammates per world, exact batch required')
        self.seats, self.count = seats, self.n // seats
        self.worlds = torch.empty_like(renderer.env[:self.count])
        self.display = Display(renderer, WORK, mesh=True)
        self.bank, self.gear = bank
        self.extra = self.stats.new_empty(self.n, 8)
        self.events = torch.empty_like(self.extra)
        self.kind = None
        p, i = ct.c_void_p, ct.c_int
        self.lib.m62_start.argtypes = [p, p, p, i, i, ct.c_uint32, i, p, i, p, i, p]
        self.lib.m62_views.argtypes = [p, p, p, i, i, p]
        self.lib.m62_step.argtypes = [p, p, p, p, i, i, i, p]
        self.step_worlds = self.lib.m62_step
        self.check(self.lib.m62_check())

    def start(self, kinds, seed):
        if len(kinds) != self.count or any(k not in range(5) for k in kinds):
            raise ValueError('one valid scenario per world required')
        if any(self.seats > (1, 1, 2, 5, 1)[k] for k in kinds):
            raise ValueError('too many controlled seats for scenario')
        self.kind = torch.tensor(kinds, device=self.stats.device, dtype=torch.int32)
        self.seed = seed
        self.reset_done(force=True)

    def reset_done(self, force=False):
        self.check(self.lib.m62_start(self.renderer.handle, self.worlds.data_ptr(), self.kind.data_ptr(),
                                      self.count, self.seats, self.seed, force, self.bank.data_ptr(),
                                      len(self.bank), self.gear.data_ptr(), self.gear.shape[1],
                                      self.stream.cuda_stream))

    def project(self):
        self.check(self.lib.m62_views(self.worlds.data_ptr(), self.renderer.env.data_ptr(),
                                      self.extra.data_ptr(), self.count, self.seats, self.stream.cuda_stream))

    def play(self, u, native=False):
        if (u.shape != self.idle.shape or u.dtype != self.idle.dtype or u.device != self.idle.device
                or not u.is_contiguous() or torch.cuda.current_stream() != self.stream):
            raise ValueError('invalid control batch or stream')
        args = (self.renderer.handle, self.worlds.data_ptr(), u.data_ptr(),
                self.events.data_ptr(), self.count, self.seats, native, self.stream.cuda_stream)
        if hasattr(self, "sound_kernel"):
            kernel,ticks = self.sound_kernel
            self.check(kernel(*args,ticks.zero_().data_ptr()))
        else:
            self.check(self.step_worlds(*args))
        return self.events


@torch.no_grad()
def verify_worlds(renderer, bank):
    # Compare one uninterrupted episode with a state copied at arbitrary boundaries.
    e = Worlds(renderer, bank)
    kinds = [i % 5 for i in range(e.count)]
    e.start(kinds, 6252)
    e.project()
    initial = e.worlds.clone()
    state = e.observe().clone()
    live = (state[:, :90].reshape(-1, 10, 9)[..., 7] > 0)
    assert live[torch.arange(e.n), state[:, 107].long()].all()
    assert (live.sum(1)[3::5] == 10).all() and (live.sum(1)[2::5] == 4).all()
    assert e.extra[3::5, 1].unique().numel() == 2

    def segment(steps):
        rows = []
        for _ in range(steps):
            rows.append(e.play(e.idle, True).clone())
            e.reset_done()
        return torch.stack(rows)

    original = segment(192)
    final = e.worlds.clone()
    e.worlds.copy_(initial)
    split = torch.cat([segment(k) for k in (3, 125, 64)])
    torch.testing.assert_close(original, split, atol=0, rtol=0)
    torch.testing.assert_close(final, e.worlds, atol=0, rtol=0)
    assert original[..., 1].sum() > 0
    assert (original[..., 3] != 6).all()

    # Each teammate has a distinct view/action stream. Even if all actions
    # are idle, the world must advance by four ticks exactly once.
    team = Worlds(renderer, bank, seats=2)
    team.start([3] * team.count, 942)
    team.project()
    state = team.observe().clone()
    idx = state[:, 107].long()
    assert (idx[::2] != idx[1::2]).all()
    assert (team.extra[::2, 1] == team.extra[1::2, 1]).all()
    before = state[torch.arange(team.n), idx * 9 + 3]
    u = team.idle.clone()
    u[::2, :, 0] = 1.
    u[1::2, :, 0] = -1.
    event = team.play(u)
    team.project()
    after = team.observe()[torch.arange(team.n), idx * 9 + 3]
    torch.testing.assert_close((after - before + 180) % 360 - 180, -4*u[:, 0, 0], atol=.002, rtol=0)
    assert (event[:, 4] == 4).all()
    print('round checks passed', flush=True)
