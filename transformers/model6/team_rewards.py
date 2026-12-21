"""Small bounded team rewards. Nothing here is an actor input."""
import numpy as np
import torch

from .rl_priors import GRID, SIZE, BANDS, CELLS

ARMS = ('outcome', 'events', 'position', 'human')
TERMS = ('win', 'objective', 'coverage', 'position', 'controls', 'view')


def prior_tables(path, device):
    with np.load(path, allow_pickle=False) as z:
        pos, view, controls, switches = [torch.as_tensor(z[k], dtype=torch.float32, device=device)
                                         for k in ('pos', 'view', 'controls', 'switches')]
    # Avoid a single mode dominating a cell. Shrink sparse angle estimates to neutral.
    strength = view.sum(-1, keepdim=True)
    view = view / view.amax(-1, keepdim=True).clamp_min(1)
    view = (view.sqrt() - .5) * strength/(strength + 50.)
    count = pos.sum(-1)
    position = (pos/pos.amax(-1, keepdim=True).clamp_min(1)).sqrt()
    return position, view, controls.flatten(1)/count[:, None], switches/count


class Rewards:
    def __init__(self, tables, worlds, arm):
        self.pos, self.heading, self.control, self.change = tables
        self.n = worlds
        self.terms = (1, 3, 4, 6)[ARMS.index(arm)]
        d = self.pos.device
        self.seen = torch.zeros(worlds, CELLS+1, device=d, dtype=torch.bool)
        self.count = torch.zeros(worlds, device=d)
        self.previous = torch.full((worlds, 5), -1, device=d, dtype=torch.long)
        self.hist = torch.zeros(worlds, 45, device=d)
        self.switches = torch.zeros(worlds, device=d)
        self.earlier = torch.ones(5, 5, dtype=torch.bool, device=d).tril(-1)
        self.pitch = self.pos.new_tensor([-10., -3., 3., 10.])
        self.speed = self.pos.new_tensor([.08, .25, .6, 1.5])

    @torch.no_grad()
    def step(self, pose, side, frame, planted, after, action, event):
        # Inputs are pre-action snapshots, except after (next objective flag)
        # and events (one row per teammate, including the per-seat tick mask).
        fresh = frame == 0
        self.seen.masked_fill_(fresh[:, None], False)
        self.count.masked_fill_(fresh, 0)
        self.previous.masked_fill_(fresh[:, None], -1)
        live = event[..., 0] > 0
        clock = side.long()*BANDS + (frame//80).long().clamp(0, BANDS-1)
        xy = (pose[..., :2]/SIZE).floor().long() + GRID//2
        valid = live & ((xy >= 0) & (xy < GRID)).all(-1)
        cell = torch.where(valid, xy[..., 0]*GRID + xy[..., 1], CELLS)
        same = (cell[:, :, None] == cell[:, None, :]) & self.earlier
        unique = valid & ~same.any(-1)
        new = (unique & ~self.seen.gather(1, cell)).sum(1)
        self.seen.scatter_(1, cell, True)
        credit = torch.minimum(new.float(), (24-self.count).clamp_min(0)) * ~fresh
        self.count += credit
        # First visit only, capped at 0.12 across all players for the whole round.
        exploration = credit*.005
        reason = event[:, 0, 3]
        transition = ~planted & after
        objective = (transition.float() * (1.-2.*side) * .15 + (reason == 3).float() * (2.*side-1.) * .10)
        before = ~planted & (frame < 115*16)
        sample = ((frame+1) % 16 == 0) & before & live.any(1)
        safe = cell.clamp_max(CELLS-1)
        position = self.pos[clock[:, None], safe]
        # Fixed denominator. A crowd cannot collect the same tile five times.
        location = (position*unique).mean(1) * sample * (.12/115)
        direction = (action[..., 0, 2] + 3*action[..., 0, 3]).long()
        speed = torch.bucketize(action[..., :2].norm(dim=-1).mean(-1), self.speed)
        self.hist.masked_fill_((frame % 16 == 0)[:, None], 0.)
        self.switches.masked_fill_(frame % 16 == 0, 0.)
        self.hist.scatter_add_(1, 5*direction+speed, live.float())
        self.switches += ((direction != self.previous) & (self.previous >= 0) & live).sum(1)
        count = self.hist.sum(1).clamp_min(1)
        # Match the joint distribution over the last second. Repeating the
        # most common single action earns only that bin's probability mass.
        overlap = torch.minimum(self.hist/count[:, None], self.control[clock]).sum(1)
        switch_error = (self.switches/count - self.change[clock]).abs()
        style = (overlap - .5 - .5*switch_error) * sample * (.10/115)
        stationary = (self.previous == 0) & (direction == 0) & valid
        yaw = ((pose[..., 3]+11.25)/22.5).floor().long() % 16
        pitch = torch.bucketize(pose[..., 4].contiguous(), self.pitch)
        angle = self.heading[clock[:, None], safe, yaw*5+pitch]
        gaze = (angle*stationary).mean(1) * sample * (.10/115)
        self.previous.copy_(direction)
        parts = torch.stack((event[:, 0, 2], objective, exploration, location, style, gaze), -1)
        return parts[:, :self.terms].sum(-1), parts


class Visits:
    """Track unique locations separately per player and life, across PPO segments."""
    def __init__(self, worlds, seats, device):
        self.seen = torch.zeros(worlds, seats, CELLS+1, device=device, dtype=torch.bool)
        self.count = torch.zeros(worlds, seats, device=device)
        self.fresh = torch.ones_like(self.count, dtype=torch.bool)

    @staticmethod
    def cell(pose):
        xy = (pose[..., :2]/SIZE).floor().long() + GRID//2
        valid = ((xy >= 0) & (xy < GRID)).all(-1)
        return torch.where(valid, xy[..., 0]*GRID + xy[..., 1], CELLS)

    @torch.no_grad()
    def step(self, before, after, event):
        self.seen.masked_fill_(self.fresh[..., None], False)
        self.count.masked_fill_(self.fresh, 0)
        # Mark the initial cell before looking up the destination. A reset
        # to a different part of the map never counts as exploration.
        self.seen.scatter_(2, self.cell(before)[..., None], True)
        dst = self.cell(after)
        live = (event[..., 0] > 0) & (event[..., 7] > 0)
        new = live & (dst < CELLS) & ~self.seen.gather(2, dst[..., None]).squeeze(-1)
        self.seen.scatter_(2, dst[..., None], True)
        self.fresh.copy_((event[..., 7] == 0) | (event[..., 1] > 0))
        self.count.add_(new)
        return new, .01 * (new & (self.count <= 10))


def deathmatch_reward(record, before, after, *, credit_damage=False):
    """Reward the player's own score and real movement. Omit the respawn jump."""
    kills, deaths = record[..., 3], record[..., 4]
    delta = (after[..., :2]-before[..., :2]).norm(dim=-1)
    movement = (delta/14.).clamp(0, 1) * (deaths == 0) * (record[..., 5] > 0)
    # At most 0.05 per ten seconds of continuous movement.
    score = kills - .5*deaths + movement*(.05/160)
    if credit_damage:
        # Partial progress can matter even if a different teammate scores.
        score = score + record[..., 1].clamp(0, 100)*.005
    return score, movement
