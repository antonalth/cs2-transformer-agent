"""Visual and latency transfer curriculum for the solo training world."""
import ctypes as ct

import torch
from torch import nn

from .team_env import DM_BUILD


def client_delay(sample):
    # First visible movement ~16 ms after an input. Add ~7 ms to capture
    # and decode. Use stable whole ticks per life to avoid losing commands.
    return (sample >= .05).long() + (sample >= .60).long() + (sample >= .93).long()


def client_motion(angles, residual, scoped, fov=40.):
    # Mirror the X11 adapter's fractional mouse counts, then apply CS2's
    # zoom ratio to the counts delivered at the current lens setting.
    cumulative = (angles/.044).cumsum(1) + residual[:, None]
    counts = cumulative.round()
    delta = torch.cat((counts[:, :1], counts[:, 1:]-counts[:, :-1]), 1)
    scale = torch.where(scoped, .818933*fov/90, 1.)
    return delta*.044*scale[:,None,None], cumulative[:, -1]-counts[:, -1]


class TickQueue:
    """Transport delay in native ticks. Keep the assigned delay until the next life."""
    def __init__(self, idle):
        self.past = idle.new_zeros(len(idle), 5, idle.size(-1))
        self.index = torch.arange(5, 9, device=idle.device)

    def push(self, action, delay, fresh):
        self.past.masked_fill_(fresh[:, None, None], 0.)
        sequence = torch.cat((self.past, action), 1)
        self.past = sequence[:, -5:].contiguous()
        index = self.index - delay[:, None]
        return sequence.gather(1, index[..., None].expand_as(action))

    @staticmethod
    def executed(ticks, fresh, delay):
        # Credit only the source ticks which arrive before death or truncation.
        # The maximum delay is five, so the final tick may land two decisions later.
        next_ticks = torch.zeros_like(ticks)
        next_ticks[:-1] = ticks[1:] * ~fresh[1:]
        remaining = ticks + next_ticks
        remaining[:-2] += next_ticks[1:-1] * ~fresh[1:-1]
        return (remaining-delay).clamp(0, 4)


class ScopeHead(nn.Module):
    """Recognize the unzoomed viewmodel using two frozen DINO regions."""
    def __init__(self, temperature):
        super().__init__()
        self.temperature = temperature
        self.net = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 48), nn.SiLU(), nn.Linear(48, 1))

    def forward(self, patches):
        x = patches.reshape(-1, 15, 20, 384)
        hand = x[:, 9:14, 12:19].mean((1, 2), dtype=torch.float32)
        scene = x[:, 3:9, 3:17].mean((1, 2), dtype=torch.float32)
        return self.net(torch.cat((hand, scene), -1)).squeeze(-1)

    def logits(self, visual, eligible):
        # A single discrete request per plan. Cooldown uses the model's own history.
        off = torch.full((len(visual), 4), -15., device=visual.device)
        off[:, 0] = torch.where(eligible, (1.7*visual-3.).clamp(-12., 3.), -15.)
        return off*self.temperature


class Transfer:
    """Training labels are kept separate from RGB and the sampled action history."""
    def __init__(self, env, step, steps, seed, profile=None):
        self.env = env
        self.lib = lib = ct.CDLL(str(DM_BUILD/'libtransfer.so'))
        p, i, f = ct.c_void_p, ct.c_int, ct.c_float
        lib.transfer_spawn.argtypes = [p, p, p, f, f, p, i, p]
        lib.transfer_color.argtypes = [p, p, p, i, p]
        self.profile = profile
        self.block = (step-1)%4
        self.high = profile in ('visual','both')
        self.lag = profile in ('latency','both')
        if profile:
            lib.transfer_matched.argtypes = [p,p,i,p,i,p]
            self.residual = env.idle.new_zeros(env.n, 2)
        if self.high:
            lib.transfer_view.argtypes = [p,p,p,p,i,p]
            self.full = env.rgb.new_empty(env.n,480,640,3)
        if lib.transfer_bytes() != env.worlds.size(1) or not env.solo:
            raise ValueError('transfer requires the matching solo FFA build')
        self.gen = torch.Generator(device=env.rgb.device).manual_seed(seed+131071)
        self.queue = TickQueue(env.idle)
        self.params = env.idle.new_zeros(env.n, 8)
        self.delay = self.params[:, 0].long()
        self.gain = self.params[:, 1].clone()
        progress = (step-1)/max(1, steps-1)
        self.phase = min(1., progress/.75)
        # Start with more scoped examples. End with mixed gear and no forced zoom.
        self.forced = .55 - .36*self.phase
        self.zoom = .60*(1.-self.phase)
        self.history = []

    def spawn(self, fresh):
        e = self.env
        rand = torch.rand(e.n, 13, device=e.rgb.device, generator=self.gen)
        self.params = torch.where(fresh[:, None], rand[:, :8], self.params)
        self.labels = torch.empty(e.n, 2, device=e.rgb.device, dtype=torch.int32)
        if self.profile:
            # The compact deathmatch HUD has transparent margins. Keep the
            # old augmentation's rectangular inventory-region multiplier at 1.
            if self.high:
                self.params[:,5] = .45/.52
            if self.lag:
                self.delay = torch.where(fresh, client_delay(rand[:,8]), self.delay)
            e.check(self.lib.transfer_matched(e.worlds.data_ptr(), fresh.data_ptr(), self.block,
                                              self.labels.data_ptr(), e.n, e.stream.cuda_stream))
            return
        # Retain clean, zero-latency lives among the delayed ones.
        d = (rand[:, 8]*5).long()+1
        d = torch.where(rand[:, 8] < .10, 0, d)
        self.delay = torch.where(fresh, d, self.delay)
        scale = torch.where(d == 0, 1., .57+.17*rand[:, 9])
        self.gain = torch.where(fresh, scale, self.gain)
        choices = rand[:, 10:].contiguous()
        e.check(self.lib.transfer_spawn(e.worlds.data_ptr(), fresh.data_ptr(), choices.data_ptr(),
                                        self.forced, self.zoom, self.labels.data_ptr(), e.n,
                                        e.stream.cuda_stream))

    def view(self):
        e = self.env
        if self.high:
            e.check(self.lib.transfer_view(e.renderer.handle, e.renderer.env.data_ptr(), self.full.data_ptr(),
                                           e.rgb.data_ptr(), e.n, e.stream.cuda_stream))
            e.rgb.copy_(e.display(e.rgb, live=True, deathmatch=True))
        else:
            e.view()
        if self.high or not self.profile:
            self.augment()

    def augment(self):
        e = self.env
        e.check(self.lib.transfer_color(e.rgb.data_ptr(), self.params.data_ptr(),
                                        self.labels.data_ptr(), e.n, e.stream.cuda_stream))

    def execute(self, action, fresh):
        issued = action
        if not self.profile:
            issued = action.clone()
            issued[..., :2] *= self.gain[:, None, None]
        play = self.queue.push(issued, self.delay, fresh)
        item, zoom = self.labels.unbind(-1)
        capable = (item == 6) | (item == 16)
        if self.profile:
            fov = torch.where(zoom == 2, torch.where(item == 6, 10., 15.), 40.)
            play[..., :2], self.residual = client_motion(
                play[..., :2], self.residual.masked_fill(fresh[:,None], 0.), zoom.bool() & capable, fov)
        self.history.append(torch.stack((self.delay, capable, zoom.bool() & capable,
                                         play[..., 10].any(1), fresh), -1))
        return play

    def finish(self, ticks):
        delay, capable, lens, request, fresh = torch.stack(self.history).unbind(-1)
        self.history.clear()
        counts = torch.stack((delay.sum(), capable.sum(), lens.sum(), request.sum(),
                              (request*capable).sum(), (lens*fresh).sum(), fresh.sum()))
        return (TickQueue.executed(ticks, fresh.bool(), delay), (capable-lens).float(), counts)
