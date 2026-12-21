"""One map, one shared world per lane. All teammates use the same neural policy."""
import ctypes as ct
from copy import copy

import numpy as np
import torch

from .rl_pilot import BUILD, WORK, Display, OUT
from .round_env import Worlds

TEAM_BUILD = BUILD.parent/'team'
DM_BUILD = BUILD.parent/'curriculum'
PRIORS = OUT/'team_priors.npz'


def spawn_points(radius, device='cuda'):
    # Training-only, ground-level points, with the original camera direction.
    with np.load(PRIORS, allow_pickle=False) as z:
        pose = z['scene'][..., :90].reshape(-1, 9)
    pose = pose[(pose[:, 7]>0) & (pose[:, 8]==0) & (pose[:, 5]<.1), :4]
    if radius:
        center = np.median(pose[:, :2], axis=0)
        pose = pose[np.linalg.norm(pose[:, :2]-center, axis=1) < radius]
    _, idx = np.unique(np.floor(pose[:, :3]/56), axis=0, return_index=True)
    if len(idx) < 150:
        raise ValueError('too few distinct spawn positions')
    return torch.tensor(pose[idx], dtype=torch.float32, device=device).contiguous()


class TeamWorlds(Worlds):
    """Separate ABI. Only call the matching 30-slot renderer and kernels."""
    def __init__(self, renderer, bank, worlds, *, dm=False, seats=5, radius=0,
                 spacing=0, reaction=0, inplace=False, ffa=False, solo=False, training_library=None):
        self.participants, self.solo = seats*2, solo
        if solo and not ffa:
            raise ValueError('solo evaluation requires FFA')
        if solo:
            seats = 1
        self.seats, self.dm, self.count = seats, dm, worlds
        self.ffa = ffa
        if ffa and not (dm and spacing):
            raise ValueError('FFA requires deathmatch spawns')
        if not (0 <= spacing <= 4096 and (reaction == 0 or 12 <= reaction <= 127)):
            raise ValueError('invalid spawn spacing or bot reaction time')
        self.tuned = bool(spacing or reaction)
        if self.tuned and not dm:
            raise ValueError('difficulty and spacing apply only in deathmatch')
        self.spacing, self.reaction = spacing, reaction
        self.n = n = seats*worlds
        if not (1 <= worlds and 10 <= self.participants <= 30 and (dm or seats==5) and n <= len(renderer.env)):
            raise ValueError('invalid roster or renderer capacity')
        self.renderer = r = copy(renderer)
        r.env = renderer.env[:n]
        self.stream = r.stream
        library = DM_BUILD/'libcurriculum.so' if self.tuned else TEAM_BUILD/'libteam.so'
        if inplace:
            library = TEAM_BUILD/'libeval_sim.so'
        if ffa:
            library = DM_BUILD/'libffa.so'
        if training_library is not None:
            assert inplace and dm and seats==5 and not ffa
            library = training_library
        self.lib = lib = ct.CDLL(str(library))
        self.check(lib.m62_check())
        if lib.m63_bytes() != r.env.size(1):
            raise ValueError('renderer and simulator layouts differ')
        self.bank, self.gear = bank
        self.points = spawn_points(radius) if dm else None
        self.worlds = torch.empty_like(r.env[:worlds])
        self.display = Display(r, WORK, mesh=True)
        self.rgb = torch.zeros(n, 240, 320, 3, device=r.device, dtype=torch.uint8)
        self.extra = torch.empty(n, 8, device=r.device)
        self.events = torch.empty_like(self.extra)
        self.idle = self.extra.new_zeros(n, 4, 11)
        self.kind = torch.full((worlds,), 3, device=r.device, dtype=torch.int32)
        self.idx = torch.arange(worlds, device=r.device)[:, None]
        p, i = ct.c_void_p, ct.c_int
        lib.m62_start.argtypes = [p, p, p, i, i, ct.c_uint32, i, p, i, p, i, p]
        lib.m62_views.argtypes = [p, p, p, i, i, p]
        lib.m62_step.argtypes = [p, p, p, p, i, i, i, p]
        self.step_worlds = lib.m68_step if ffa else lib.m62_step
        self.step_worlds.argtypes = lib.m62_step.argtypes
        lib.m63_view.argtypes = [p, p, p, i, p]
        lib.m63_respawn.argtypes = [p, p, i, i, p, i, p, i, p]
        if self.tuned:
            lib.m64_respawn.argtypes = [p, p, i, i, p, i, p, i, i, i, p]
            if self.solo:
                lib.m68_solo.argtypes = lib.m64_respawn.argtypes
        lib.m63_state.argtypes = [p, p, i, p, i, p]

    def start(self, seed):
        self.seed = seed
        self.reset_done(force=True)
        self.project()
        rows = self.scan()
        control = self.select(rows)
        if ((control[..., 13] != 0).any() or (control[..., 7] <= 0).any()
                or (not self.ffa and not (control[..., 6] == control[:, :1, 6]).all())
                or not (rows[..., 13].sum(1) == self.participants-self.seats).all()
                or not ((rows[..., 7] > 0).sum(1) == self.participants).all()):
            raise RuntimeError('invalid roster')
        ids = self.ids().sort(1).values
        if not (ids.diff(dim=1) == 1).all():
            raise RuntimeError('duplicate or missing player POV')

    def reset_done(self, force=False):
        self.check(self.lib.m62_start(self.renderer.handle, self.worlds.data_ptr(), self.kind.data_ptr(),
                                      self.count, 5, self.seed, force, self.bank.data_ptr(),
                                      len(self.bank), self.gear.data_ptr(), self.gear.shape[1],
                                      self.stream.cuda_stream))
        if self.dm:
            args = (self.renderer.handle, self.worlds.data_ptr(), self.count, self.participants//2,
                    self.points.data_ptr(), len(self.points), self.gear.data_ptr(), self.gear.size(1))
            if self.tuned:
                fn = self.lib.m68_solo if self.solo else self.lib.m64_respawn
                self.check(fn(*args, self.spacing, self.reaction, self.stream.cuda_stream))
            else:
                self.check(self.lib.m63_respawn(*args, self.stream.cuda_stream))

    def ids(self):
        return (self.extra[:, 2]*9).round().long().view(self.count, self.seats)

    def select(self, rows):
        return rows[self.idx, self.ids()]

    def scan(self, contact=False):
        rows = self.extra.new_empty(self.count, 30, 14)
        self.check(self.lib.m63_state(self.renderer.handle, self.worlds.data_ptr(), self.count,
                                      rows.data_ptr(), contact, self.stream.cuda_stream))
        return rows

    def view(self):
        self.check(self.lib.m63_view(self.renderer.handle, self.renderer.env.data_ptr(),
                                     self.rgb.data_ptr(), self.n, self.stream.cuda_stream))
        self.rgb.copy_(self.display(self.rgb, live=True))
        return self.rgb


def contacts(records):
    """Exposure includes no-contact lives and trailing empty time.

    A sighting episode is separated by at least 1 s out of view or a respawn.
    A damage exchange can also begin off screen. Report both counts.
    """
    visible, dealt, hurt, kills, deaths, ticks = np.moveaxis(records, -1, 0)
    active = ticks > 0
    seconds = float(ticks.sum()/64)
    def rate(x):
        return round(seconds/int(x), 2) if x else None

    def episodes(mask):
        gap = np.full(mask.shape[1], 16)
        opened = np.zeros_like(mask, dtype=bool)
        for t, row in enumerate(mask):
            opened[t] = row & (gap >= 16) & active[t]
            gap = np.where(row, 0, gap+1)
            gap[deaths[t] > 0] = 16
        return opened

    mask = (visible > 0) & active
    seen = episodes(mask)
    exchanges = episodes((dealt > 0) | (hurt > 0))
    # Attribute incoming and outgoing damage to the same episode, even
    # when each happens on a different tick. Never cross a respawn.
    ids = exchanges.T.ravel().cumsum()
    outgoing = np.unique(ids[(active & (dealt > 0)).T.ravel()])
    incoming = np.unique(ids[(active & (hurt > 0)).T.ravel()])
    mutual = np.intersect1d(outgoing, incoming, assume_unique=True)
    first = np.where(mask.any(0), mask.argmax(0)/16., np.nan)
    intervals = [np.diff(np.flatnonzero(lane))/16. for lane in seen.T]
    gaps = np.concatenate(intervals)
    return dict(player_seconds=round(seconds, 2), sightings=int(seen.sum()),
                seconds_per_sighting=rate(seen.sum()), exchanges=int(exchanges.sum()),
                seconds_per_exchange=rate(exchanges.sum()), outgoing=len(outgoing),
                seconds_per_outgoing=rate(len(outgoing)), mutual=len(mutual),
                kills=int(kills.sum()), deaths=int(deaths.sum()),
                first_median_s=float(np.nanmedian(first)) if mask.any() else None,
                no_sighting=int((~mask.any(0)).sum()),
                gap_p50_s=float(np.median(gaps)) if len(gaps) else None,
                gap_p90_s=float(np.percentile(gaps, 90)) if len(gaps) else None,
                visible_fraction=round(float(mask.sum()/max(1, active.sum())), 4))


def activity(before, after, events):
    active = events[..., 0] > 0
    dealt = (after[..., 11]-before[..., 11]).clamp_min(0)
    hurt = (before[..., 7]-after[..., 7]).clamp_min(0)
    kills = (after[..., 9]-before[..., 9]).clamp_min(0)
    deaths = (after[..., 10]-before[..., 10]).clamp_min(0)
    return torch.stack((before[..., 12], dealt, hurt, kills, deaths, events[..., 0]), -1)*active[..., None]
